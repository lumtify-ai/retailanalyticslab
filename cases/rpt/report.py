"""EVERY published number of the RPT series (6 articles, `/rpt/repeat-order/`) is printed here.

    cd cases\\rpt
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python report.py [--story HIT:LATE] > output\\report.txt

Standing rule: a number is added here before it enters an article; the shared number
check (`python -m retail_analytics.number_check --articles ../../site/src/content/article/rpt/repeat-order
--report output/report.txt`) checks that every number in the articles appears in this
output. Numbers are printed in English (thousands comma, decimal point, `12.3%`,
`−3.2%`, money as `TRY 12,503`). Invented numbers are forbidden; hand-set narrative
numbers are only in NARRATIVE ASSUMPTIONS, labelled there.

Sections (with these headings, in this order):

    A (published v4 tables + referee; this file)
    === STORY ===        article 1: two scenes (`story_select`), plan, initial buy, Banu's
                         RPT, store tables, true demand and lost sales (referee), the fate
                         of Banu's RPTs (FIFO), how many questions in a season, the hit's end
    === DECISION ===     article 2: suppliers, life-cycle shares, the curve left after
                         arrival, the decision-time Simple adjustment on the hit
    === CENSORING ===    article 3: four layers, WAPE / bias against the referee (AW24,
                         SS25 × h), the curve's censoring (raw / adjusted / true),
                         category × wave
    B (game; `report_b.py`)
    === CANDIDATE ===    article 4
    === QUANTITY ===     article 5
    === RESULT ===       article 6 (allocation choice, arms, decomposition, oracle, story options)
    === PATHS ===        article 6 ("was it luck": 5 paths)
    === NARRATIVE ASSUMPTIONS ===
    === CONSERVATION ===

The report is first written to a buffer; if the conservation checks fail not a single
line goes to stdout, the message goes to stderr, exit code 1 (`buffered`). Every
difference and ratio printed is computed from the printed operands (`shown`, `diff`,
`ratio`, `pct_ratio`): an "A → B (+C)" line holds with hand arithmetic. Measured time is
not printed: two runs with the same input are byte for byte the same.

The English report has the Turkish report's lines in the same order and the same
numbers in each line in the same order; `tests/test_parity.py` compares them.

PLAN (Ruling R8). The plan is not published: it is read from
`engine.policy_view(engine.world())` (the option plan Lumoda sees) and given to
`story_select.summary(plan=)`; no plan CSV is read.

REFEREE. The estimate is the input, the referee is the measure. `retail_analytics.referee`
is imported only here (the published world's truth: the story's true demand,
CENSORING's WAPE); the `repeat_order` package does not see it (`tests/test_leak.py`).
The truth of the game runs comes from each run's `Run.truth` (`metrics`). Without the
referee cache the command that builds it goes to stderr, exit code 1.

CACHE. The game's 14 + 4 runs and the paths' learning are read from `output/runs`,
`output/paths` (`game.preparation`, `game.all_arms`; a ~4.5 hour grid). The report does
not enter the run code digest (Ruling R3): changing this file does not break the cache.
How many runs came from the cache goes to stderr; a run missing from the cache runs the
engine (minutes).
"""

import argparse
import contextlib
import io
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import referee

from repeat_order import (candidate, censoring, curve, engine, game, metrics, policy, prepare, source, story,
                          story_select)

warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
REFEREE_COMMAND = "cd cases\\shared && ..\\..\\.venv\\Scripts\\python -m retail_analytics.referee"
REFEREE_FILES = (referee.UNMET_FILE, referee.SUBSTITUTE_FILE, "meta.json")

GAME = game.GAME                          # ("AW24", "SS25")
STORY_SEASON = "SS25"
PREVIOUS_SEASON = {"SS25": "AW24", "AW24": "SS24"}
DECISION_H = story_select.STORY_WEEK      # 3: the first Monday of Banu's rule
WEEKS = censoring.DECISION_WEEKS          # 2..6
ORIGINS = ("Domestic", "Nearshore", "Far East")
HIT_THRESHOLD = censoring.HIT_THRESHOLD   # true / plan ≥ 1.5

# The layer names (censoring.LAYER_NAME is stale from v3: b and d come from the
# decision-time Simple)
LAYER_NAME = {
    "a": "a  raw sales (report)",
    "b": "b  Simple at decision (D) ÷ h × weeks",
    "c": "c  raw sales ÷ raw curve (FRR)",
    "d": "d  Simple at decision (D) ÷ adj. curve",
    "a_rate": "   raw rate × weeks",
    "c_adj_curve": "   raw sales ÷ adjusted curve",
    "plan": "   buyer plan",
}

# The hand-set numbers of the story (articles 1–3): not from the data. A change of value
# is written to the register.
#   meeting_time                the scene of article 1 ("Monday, 09:15")
#   frr_*                       Fisher, Rajaram and Raman (2001): the error of the season
#                               forecast from the first two weeks' sales 8%, of the buying
#                               committee's pre-season forecast 55%
NARRATIVE_ASSUMPTIONS = {"meeting_time": "09:15", "frr_first_two_weeks_error": 0.08,
                         "frr_buying_committee_error": 0.55, "frr_year": 2001}


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------

def _none(x) -> bool:
    if x is None or x is pd.NaT:
        return True
    try:
        return bool(isinstance(x, (float, np.floating)) and np.isnan(x))
    except TypeError:
        return False


def _is_zero(text: str) -> bool:
    return text.lstrip("-").replace(".", "").replace(",", "").strip("0") == ""


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    text = f"{float(x):,.{decimals}f}"
    if _is_zero(text):
        text = text.lstrip("-")
    return text.replace("-", "−")


def y(x, decimals: int = 1) -> str:
    """A percentage (x a ratio): 0.123 → 12.3%; negative → −3.2%."""
    if _none(x):
        return "—"
    body = s(abs(100 * float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def try_(x, decimals: int = 0) -> str:
    """A TRY amount: TRY 4,978,979 · TRY −12,503."""
    return "—" if _none(x) else f"TRY {s(x, decimals)}"


def mn(x, decimals: int = 2) -> str:
    """Millions: 8,688,770 → 8.69 million."""
    return "—" if _none(x) else f"{s(float(x) / 1e6, decimals)} million"


def product_name(model_name: str) -> str:
    """The model name, a word repeated in a row once (some accessory names in the data
    repeat the subcategory)."""
    words: list[str] = []
    for k in str(model_name).split():
        if not words or words[-1] != k:
            words.append(k)
    return " ".join(words)


def d_(date) -> str:
    return pd.Timestamp(date).strftime("%Y-%m-%d") if not _none(date) and pd.notna(date) else "—"


# Every difference and ratio printed is computed from the PRINTED (rounded) values of
# its operands.

def shown(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints."""
    return float(f"{float(x):.{decimals}f}")


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` places."""
    return shown(shown(b, decimals) - shown(a, decimals), decimals)


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a / b, both as printed."""
    den = shown(b, decimals_b)
    return shown(a, decimals_a) / den if den else None


def pct_ratio(a, b, decimals: int = 1) -> float | None:
    """The ratio of two rates' printed percentages: 22.4% / 39.4%."""
    return ratio(100 * float(a), 100 * float(b), decimals, decimals)


def share(a, b) -> float | None:
    """The ratio of two printed counts (to print as a percentage)."""
    return ratio(a, b)


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text) or, if conservation breaks, (1, "")
    and the message to stderr. The report writes not a line to stdout before the
    conservation checks."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    return 0, buf.getvalue()


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------

def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; those that fail raise AssertionError with their names.
    Returns: the number of checks."""
    if not checks:
        raise AssertionError("conservation: no checks")
    errors = [name for name, ok in checks if not bool(ok)]
    if errors:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(errors))
    return len(checks)


def fifo_checks(fa: pd.DataFrame, label: str) -> list[tuple[str, bool]]:
    """The `story.rpt_fate` buckets: they split the units entered exactly, none
    negative, the to-stores range inside what left before exit, the RPT in the DC at
    exit does not exceed the DC at exit."""
    k = fa[["rpt_to_exit", "rpt_to_outlet", "rpt_dc_left"]]
    return [
        (f"{label}: FIFO buckets = RPT entered", bool((k.sum(axis=1) == fa["rpt_in"]).all())),
        (f"{label}: FIFO buckets ≥ 0", bool((k >= 0).all().all())),
        (f"{label}: to stores low ≤ high ≤ out before exit",
         bool(((fa["rpt_to_stores_low"] <= fa["rpt_to_stores_high"])
               & (fa["rpt_to_stores_high"] <= fa["rpt_to_exit"])).all())),
        (f"{label}: RPT in the DC at exit ≤ DC at exit",
         bool((fa["rpt_dc_at_exit"] <= fa["dc_at_exit"]).all())),
    ]


def metric_checks(o: pd.DataFrame, sz: dict, label: str) -> list[tuple[str, bool]]:
    """Arm metrics: the option table's total equals the season summary (Δprofit, the
    recovered and its parts), recovered = permanent + substituted (each option), wasted
    RPT ≤ entered ≤ ordered."""
    d = [(f"{label}: Σ option Δprofit = season Δprofit", abs(float(o["d_profit"].sum()) - sz["d_profit"]) < 1.0)]
    for c in ("recovered", "recovered_permanent", "recovered_substituted"):
        d.append((f"{label}: Σ option {c} = season {c}", abs(float(o[c].sum()) - sz[c]) < 1e-6))
    d.append((f"{label}: recovered = permanent + substituted",
              bool(np.allclose(o["recovered"], o["recovered_permanent"] + o["recovered_substituted"]))))
    d.append((f"{label}: wasted RPT ≤ RPT entered ≤ ordered",
              bool(((o["rpt_wasted"] <= o["rpt_in"]) & (o["rpt_in"] <= o["rpt"])).all())))
    return d


# ---------------------------------------------------------------------------
# Input gates
# ---------------------------------------------------------------------------

def referee_missing(folder: Path) -> list[str]:
    """The files missing from the referee cache and the command that builds it (empty if all there)."""
    missing = [d for d in REFEREE_FILES if not (Path(folder) / d).exists()]
    if not missing:
        return []
    return [f"{', '.join(missing)} not in {folder}. Run first: {REFEREE_COMMAND}"]


def _parse(argv: list[str] | None) -> argparse.Namespace:
    a = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    a.add_argument("--story", metavar="HIT:LATE", default=None,
                   help=f"overrides the scenes (default story_select.EXECUTOR_CHOICE "
                        f"{story_select.EXECUTOR_CHOICE})")
    a.add_argument("--referee", type=Path, default=referee.REFEREE_DIR,
                   help=f"the referee cache (default {referee.REFEREE_DIR})")
    return a.parse_args(argv)


# ---------------------------------------------------------------------------
# Data (A): published tables, plan, referee, layers, curves, story
# ---------------------------------------------------------------------------

@dataclass
class DataA:
    H: game.Preparation                # path 0's realised history and what it learnt
    opt: pd.DataFrame                  # options + season_plan, exit_plan (policy view)
    t: dict
    cw: pd.DataFrame                   # the game seasons' cell-week panel
    panel: pd.DataFrame                # the game seasons' option panel
    f: pd.DataFrame                    # the story choice's feature table (SS25)
    story: story_select.Story
    sm: dict                           # story_select.summary (with the plan)
    gg: pd.DataFrame                   # referee true demand, cell-day (Collection, FULL seasons)
    unmet: pd.DataFrame                # referee unmet demand, the game seasons' Collection SKUs
    truth: pd.DataFrame                # true demand per option (launch → markdown / exit)
    layer: dict                        # season → layer table (every h)
    error: dict                        # season → error table (against the referee)
    curve_rebuilt: dict                # season → the adjusted curve rebuilt inside the report
    curve_cat: dict                    # season → adjusted curve, category × wave
    curve_true: dict = field(default_factory=dict)        # (season, target) → the game season's true curve
    curve_past_true: dict = field(default_factory=dict)   # season → the learning seasons' true curve
    curve_cat_true: dict = field(default_factory=dict)    # season → true curve, category × wave
    substitute: pd.DataFrame | None = None                # referee substitute sales, game Collection SKUs
    dc_next: dict = field(default_factory=dict)           # option → (day, DC stock)
    rpt_pub: pd.DataFrame | None = None                   # published RPT orders
    fate: dict = field(default_factory=dict)              # season → published RPT fate (FIFO)

    @property
    def lrn(self):
        return self.H.learnt


def _add_plan(opt: pd.DataFrame) -> pd.DataFrame:
    """The season plan Lumoda sees, on the option table (R8): `policy_view`."""
    pb = engine.policy_view(engine.world())
    p = pb.options[["option_id", "season_plan", "exit_plan", "initial_buy"]].rename(
        columns={"initial_buy": "initial_buy_world"})
    p = p.assign(option_id=p["option_id"].astype(str))
    return opt.assign(option_id=opt["option_id"].astype(str)).merge(p, on="option_id", how="left")


def prepare_a(referee_dir: Path, force: tuple[str, str] | None = None) -> DataA:
    """Every input of the A sections (the substeps that write to stdout go to stderr in the caller)."""
    H = game.preparation(0, progress=None)
    opt = _add_plan(H.learnt.options)

    # Layers (decision time), the curve rebuilt (conservation) and the category × wave curve
    layer, curve_rebuilt, curve_cat = {}, {}, {}
    con = source.connect()
    try:
        path = prepare.daily_path(prepare.DEFAULT_OUTPUT, con)
        find = prepare.multiplier_finder(con, path)
        for G in GAME:
            eg = H.learnt.curves[G]
            last = max(policy.decision_dates(opt, G))
            day = prepare.pool_daily(path, con, game.censoring_pool(opt, G), last + pd.Timedelta(days=1))
            layer[G] = pd.concat([censoring.season_layers(G, h, day, opt, find, eg[("raw", "markdown")],
                                                          eg[("adjusted", "markdown")]) for h in WEEKS],
                                 ignore_index=True)
            del day
            past = source.past_seasons(G)
            t0 = curve.game_start(opt, G)
            day = prepare.pool_daily(path, con, curve.past_pool(opt, past), t0)
            demand = curve.past_demand(day, opt, G, find(t0))
            del day
            curve_rebuilt[G] = curve.learn_curve(demand, opt, past, "adjusted")
            curve_cat[G] = curve.learn_curve(demand, opt, past, "adjusted", ("category", "wave"))
            del demand
    finally:
        con.close()

    # Published tables, panels, story
    t = source.load()
    cw = source.cell_week(t, opt, GAME)
    panel = source.option_panel(t, opt, cw, GAME)
    f = story_select.features(t, opt, cw)
    # R9: in the late scene Banu's RPT must have made a loss; the criterion comes from the game runs as data
    f = story_select.add_banu_loss(f, banu_profit_difference(H, STORY_SEASON))
    st = story_select.choose(t, opt, cw, force=force, f=f)
    sm = story_select.summary(t, opt, cw, f, st, plan=opt.set_index("option_id")["season_plan"])

    # Referee: true demand (cell-day) and unmet demand (permanent / substituted)
    rf = referee.read(referee_dir)
    col = opt[(opt["line"] == "Collection") & opt["season_code"].isin(source.FULL_SEASONS)]
    gg = metrics.true_daily(t["sales"], rf["unmet_demand"], rf["substitute_sales"], t["product"],
                            col["option_id"])
    u = t["product"][["product_id", "option_id"]].astype(str)
    game_col = set(col.loc[col["season_code"].isin(GAME), "option_id"])
    u = u[u["option_id"].isin(game_col)]
    unmet = rf["unmet_demand"]
    unmet = unmet[unmet["product_id"].astype(str).isin(set(u["product_id"]))]
    unmet = unmet.assign(product_id=unmet["product_id"].astype(str), store_id=unmet["store_id"].astype(str))
    unmet = unmet.merge(u, on="product_id").reset_index(drop=True)
    sub_ = rf["substitute_sales"]
    sub_ = sub_[sub_["product_id"].astype(str).isin(set(u["product_id"]))]
    sub_ = sub_.assign(product_id=sub_["product_id"].astype(str), store_id=sub_["store_id"].astype(str))
    sub_ = sub_.merge(u, on="product_id").reset_index(drop=True)
    del rf
    truth = censoring.true_demand(gg, opt)
    error = {G: censoring.error_table(layer[G], truth) for G in GAME}

    v = DataA(H=H, opt=opt, t=t, cw=cw, panel=panel, f=f, story=st, sm=sm, gg=gg, unmet=unmet, truth=truth,
              layer=layer, error=error, curve_rebuilt=curve_rebuilt, curve_cat=curve_cat, substitute=sub_)
    for G in GAME:
        for target in ("markdown", "exit"):
            v.curve_true[(G, target)] = curve.learn_curve(None, opt, [G], "true", target=target, truth=gg)
        v.curve_past_true[G] = curve.learn_curve(None, opt, source.past_seasons(G), "true", truth=gg)
        v.curve_cat_true[G] = curve.learn_curve(None, opt, [G], "true", ("category", "wave"), truth=gg)

    # The DC stock the day after the story Monday (daily `dc_stock`; the loader reads Mondays)
    with source.connect() as con:
        for oid in (st.hit_option, st.late_option):
            o = opt.set_index("option_id").loc[oid]
            day = pd.Timestamp(o["launch_date"]) + pd.Timedelta(days=7 * DECISION_H + 1)
            d = con.execute("select sum(d.units) from dc_stock d join product u using (product_id) "
                            "where u.option_id = ? and d.date = ?", [oid, day.date()]).fetchone()[0]
            v.dc_next[oid] = (day, float(d or 0))
    v.rpt_pub = story.rpt_orders(t, opt)
    for G in (PREVIOUS_SEASON[STORY_SEASON], STORY_SEASON):
        v.fate[G] = story.rpt_fate(t, opt, G)
    return v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _o(v: DataA, oid: str) -> pd.Series:
    return v.opt.set_index("option_id").loc[oid]


def _mon(o: pd.Series, h: float) -> pd.Timestamp:
    return pd.Timestamp(o["launch_date"]) + pd.Timedelta(days=round(7 * float(h)))


def _col(v: DataA, season: str) -> pd.DataFrame:
    o = v.opt
    return o[(o["season_code"] == season) & (o["line"] == "Collection")]


def _weekly_truth(v: DataA, oid: str) -> pd.DataFrame:
    """The option's weeks from launch: true demand (referee; store + online), unmet
    demand, permanent loss, substituted, and the stores' (ONL excluded) unmet demand."""
    o = _o(v, oid)
    lan = pd.Timestamp(o["launch_date"])
    g = v.gg[v.gg["option_id"] == oid]
    g = g.assign(h=(pd.to_datetime(g["date"]) - lan).dt.days // 7)
    k = v.unmet[v.unmet["option_id"] == oid]
    k = k.assign(h=(pd.to_datetime(k["date"]) - lan).dt.days // 7)
    r = pd.DataFrame({"demand": g.groupby("h")["demand"].sum()})
    for c in ("unmet_demand", "permanent_loss", "substituted"):
        r[c] = k.groupby("h")[c].sum()
    r["unmet_store"] = k[k["store_id"] != source.ONLINE].groupby("h")["unmet_demand"].sum()
    # sales (clean, positive; store + online) − substitutes received from other products =
    # own sales; true demand = own sales + unmet demand (the referee's definition)
    u = v.t["product"][["product_id", "option_id"]].astype(str)
    sku = set(u.loc[u["option_id"] == oid, "product_id"])
    sa = v.t["sales"]
    sa = sa[sa["product_id"].astype(str).isin(sku) & (sa["units"] > 0)]
    r["sales"] = sa.groupby(((pd.to_datetime(sa["date"]) - lan).dt.days // 7).to_numpy())["units"].sum()
    sb = v.substitute[v.substitute["option_id"] == oid]
    r["substitute_received"] = sb.groupby(((pd.to_datetime(sb["date"]) - lan).dt.days // 7).to_numpy())["units"].sum()
    r = r.fillna(0.0).sort_index()
    r["own_sales"] = r["sales"] - r["substitute_received"]
    return r


def banu_profit_difference(H, season: str) -> pd.Series:
    """option_id → the option profit of Banu's run (current, a: the published world) − that
    of the no-RPT run (the same demand seed), the season's Collection options (from the
    game runs' cache; the late criterion of Ruling R9 as data to
    `story_select.add_banu_loss`)."""
    none = game.run_arm(H, "no_rpt", "a", progress=None)
    o = metrics.summary(H.run, season, metrics.summary(none, season))
    return o.set_index("option_id")["d_profit"]


def _store_truth(v: DataA, oid: str, h: int) -> pd.DataFrame:
    """True demand and unmet demand (permanent / substituted) per store up to Monday h."""
    o = _o(v, oid)
    lan = pd.Timestamp(o["launch_date"])
    end = lan + pd.Timedelta(days=7 * h)
    g = v.gg[(v.gg["option_id"] == oid) & (v.gg["date"] >= lan) & (v.gg["date"] < end)]
    k = v.unmet[(v.unmet["option_id"] == oid) & (v.unmet["date"] >= lan) & (v.unmet["date"] < end)]
    r = pd.DataFrame({"true_demand": g.groupby("store_id")["demand"].sum()})
    for c in ("unmet_demand", "permanent_loss", "substituted"):
        r[c] = k.groupby("store_id")[c].sum()
    return r.fillna(0.0)


# ---------------------------------------------------------------------------
# STORY (article 1)
# ---------------------------------------------------------------------------

def sk(x) -> str:
    """Without decimals if whole, else with one (13 · 13.5)."""
    return s(x, 0) if float(x) == round(float(x)) else s(x, 1)


def span(series: pd.Series) -> str:
    """min–max; one value if equal."""
    a, b = series.min(), series.max()
    return sk(a) if a == b else f"{sk(a)}–{sk(b)}"


def typical_lead_time(sup: pd.DataFrame) -> dict:
    """Origin → the suppliers' median RPT lead time (weeks; may be fractional: Far East
    13.5). The DECISION table and the STORY use the same value."""
    return {m: float(sup.loc[sup["origin"] == m, "repeat_order_weeks"].median()) for m in ORIGINS}


def _supply_summary(v: DataA) -> None:
    sup = v.t["supplier"]
    tip = typical_lead_time(sup)
    sub("Suppliers: how many weeks before launch the initial order is placed, RPT lead time, MOQ")
    for m in ORIGINS:
        g = sup[sup["origin"] == m]
        print(f"  {m:9s} {len(g)} suppliers: initial order {span(g['initial_order_weeks'])} weeks before launch "
              f"(median {sk(g['initial_order_weeks'].median())}); RPT lead time {span(g['repeat_order_weeks'])} weeks "
              f"(median {sk(tip[m])}); MOQ {span(g['moq_per_option'])} units")
    print(f"  ({sup['origin'].nunique()} origins: {', '.join(ORIGINS)}; Nearshore = Egypt)")


def _scene_summary(v: DataA, which: str, s_: dict) -> None:
    o = _o(v, s_["option_id"])
    g = v.truth.set_index("option_id").loc[s_["option_id"]]
    print(f"  {product_name(s_['model_name'])} {s_['colour']} ({s_['option_id']}; {s_['subcategory']}, "
          f"{s_['season_code']}, wave {s_['wave']})")
    print(f"  supplier {s_['supplier']} ({s_['country']}, {s_['origin']}); RPT lead time {s_['repeat_order_weeks']} "
          f"weeks; MOQ {s(s_['moq'])}")
    print(f"  launch {s_['launch']}, markdown start {s_['markdown']}, exit {d_(o['exit_date'])}; "
          f"launch to markdown {s(o['selling_weeks'], 1)} weeks")
    plan, plan_x = float(o["season_plan"]), float(o["exit_plan"])
    print(f"  plan (launch → markdown) {s(plan)}; plan (launch → exit) {s(plan_x)}; initial buy "
          f"{s(s_['initial_buy'])} (initial buy / plan {y(ratio(s_['initial_buy'], plan))}; "
          f"initial buy − plan {s(diff(plan, s_['initial_buy']))})")
    print(f"  [referee] true demand launch → markdown {s(g['true_to_markdown'])} = {s(ratio(g['true_to_markdown'], plan), 2)} "
          f"× the plan, {s(ratio(g['true_to_markdown'], s_['initial_buy']), 2)} × the initial buy; launch → exit "
          f"{s(g['true_to_exit'])}")
    h = s_["story_week"]
    print(f"  Monday {h} ({d_(_mon(o, h))}) morning: sales in {h} weeks (store + online) {s(s_['sold'])} "
          f"(weekly {' / '.join(s(x) for x in s_['weekly_sales'])}; online {s(s_['online_sales'])}); sales / initial "
          f"buy {y(share(s_['sold'], s_['initial_buy']))}")
    print(f"    shipped from the DC to the stores {s(s_['shipped'])}; chain STR {y(s_['str'])} (sales ÷ "
          f"shipped; Banu's threshold {y(s_['banu_threshold'], 0)}: "
          f"{'fires' if s_['banu_trigger'] else 'does not fire'})")
    print(f"    DC {s(s_['dc_stock'])}, store stock {s(s_['store_stock'])}, in-stock stores "
          f"{s(s_['in_stock_stores'])}/{s(s_['carrying_stores'])}; stores with ≥ {story_select.OUT_OF_STOCK_DAY_THRESHOLD} "
          f"out-of-stock days {s(s_['out_of_stock_stores'])} (at most {s(s_['out_of_stock_max'], 1)} days, size mean)")
    day, d = v.dc_next[s_["option_id"]]
    print(f"    the next day ({d_(day)}) DC stock {s(d)} (after that morning's replenishment left)")


def _rpt_line(v: DataA, s_: dict) -> None:
    r = s_["rpt"]
    o = _o(v, s_["option_id"])
    if not r:
        print("  Banu's rule placed no RPT.")
        return
    half = 0.5 * s_["initial_buy"]
    print(f"  Banu's rule: 50% of the initial buy = {s(half)} → up to the MOQ and a multiple of 10 → {s(r['units'])} units; "
          f"ordered {r['order']} (launch + {s(r['order_h'])} weeks)")
    print(f"    planned delivery {r['planned_delivery']} (launch + {s(r['order_h'] + s_['repeat_order_weeks'])} weeks), "
          f"actual {r['delivery']} (launch + {s(r['delivery_h'], 1)} weeks; delay {s(r['delay_days'])} days); "
          f"{s(r['days_before_markdown'])} days ({s(r['days_before_markdown'] / 7, 1)} weeks) before markdown")
    order_, delivered = pd.Timestamp(r["order"]), pd.Timestamp(r["delivery"])
    d = candidate.state_from_tables(v.t, order_, [s_["option_id"]]).iloc[0]
    print(f"    order to arrival {s((delivered - order_).days)} days ({s((delivered - order_).days / 7, 1)} weeks); on the order "
          f"morning (Monday {s(r['order_h'])}) sales {s(d['sold'])}, shipped {s(d['shipped'])}, STR "
          f"{y(d['str'])}; DC {s(d['dc_units'])}, store stock {s(d['store_units'])}")
    print(f"    rejected in quality control {s(r['rejected'])}, entered the DC {s(r['entered'])}; of the "
          f"{s(r['arrival_carrying'])} stores carrying it in the arrival week {s(r['arrival_empty'])} empty "
          f"({y(share(r['arrival_empty'], r['arrival_carrying']))}), empty and no sales in the last "
          f"{story_select.NO_SALES_DAYS} days {s(r['arrival_no_sales'])}")
    print(f"    fate (FIFO, the DC does not tell batches apart): on the exit morning ({d_(o['exit_date'])}) in the DC "
          f"{s(r['rpt_dc_at_exit'])} (share of the RPT entered {y(share(r['rpt_dc_at_exit'], r['entered']))}; all goods "
          f"in the DC {s(r['dc_at_exit'])}); left the DC before exit {s(r['to_exit'])} (to stores "
          f"{s(r['to_stores_low'])}–{s(r['to_stores_high'])}, the rest online)")
    print(f"    after exit with the outlet transfer {s(r['to_outlet'])}; left in the DC from the RPT at the end of the window "
          f"{s(r['dc_left'])}; in the chain at the end of the window (DC {s(r['dc_last'])} + shelf {s(r['shelf_last'])}) "
          f"{s(r['left_at_end'])}, RPT left unsold (min(entered, left)) {s(r['wasted'])}")


def _store_table(v: DataA, oid: str, h: int, ids: list[str] | None, n: int = 5) -> pd.DataFrame:
    mt = story.store_table(v.t, v.cw, oid, h)
    mg = _store_truth(v, oid, h)
    mt = mt.join(mg, on="store_id").fillna({c: 0.0 for c in mg.columns})
    chosen = mt[mt["store_id"].isin(ids)] if ids is not None else mt.head(n)
    print(f"  {'store':22s} {'type':9s} {'sales':>6s} {'in-stock d':>10s} {'oos d':>7s} {'stock':>5s} "
          f"{'sizes':>9s} | {'true demand':>12s} {'unmet demand':>13s} {'perm.':>6s} {'subst':>5s}")
    for _, m in chosen.iterrows():
        print(f"  {str(m['name'])[:22]:22s} {str(m['type'])[:9]:9s} {s(m['sales']):>6s} "
              f"{s(m['in_stock_days_mean'], 1) + '/' + s(m['open_days']):>10s} {s(m['out_of_stock_days_mean'], 1):>7s} "
              f"{s(m['stock']):>5s} {s(m['in_stock_sizes']) + '/' + s(m['sizes']):>9s} | {s(m['true_demand']):>12s} "
              f"{s(m['unmet_demand']):>13s} {s(m['permanent_loss']):>6s} {s(m['substituted']):>5s}")
    print(f"  ({len(mt)} carrying stores; in-stock / out-of-stock days the size mean; true demand and unmet demand "
          f"from the referee, the chain does not see them)")
    return mt


def _out_of_stock_comparison(m: pd.DataFrame) -> None:
    """The stores with the most and the fewest out-of-stock days in the table: the sales
    ratio in the report against the true-demand ratio (out-of-stock days cut sales, not
    demand)."""
    most = m.sort_values(["out_of_stock_days_mean", "sales"], ascending=[False, False]).iloc[0]
    least = m.sort_values(["out_of_stock_days_mean", "sales"], ascending=[True, False]).iloc[0]
    print(f"  the store with the most out-of-stock days ({most['name']}, {s(most['out_of_stock_days_mean'], 1)} days) "
          f"against the one with the fewest ({least['name']}, {s(least['out_of_stock_days_mean'], 1)} days): sales "
          f"{s(most['sales'])} / {s(least['sales'])} = {s(ratio(most['sales'], least['sales']), 2)} ×; true demand "
          f"{s(most['true_demand'])} / {s(least['true_demand'])} = {s(ratio(most['true_demand'], least['true_demand']), 2)} ×")


def _rank(sales: pd.Series, store_id: str) -> tuple[int, int]:
    """The store's sales rank (1 = the most; ties take the best rank) and the number of stores."""
    return int(sales.rank(ascending=False, method="min")[store_id]), len(sales)


def _store_ranks(v: DataA, hit: dict, late: dict) -> None:
    """The chain sales rank of the stores of the late scene: in the belt (from launch to
    the Monday of the week the RPT arrived; among all carrying stores) and in the jacket
    (from launch to Monday 4 and the whole season, launch → exit)."""
    lid, hid = late["option_id"], hit["option_id"]
    arrival = v.f.set_index("option_id").loc[lid, "arrival"]
    ad = story_select.arrival_state(v.t, v.cw, pd.DataFrame({"option_id": [lid], "arrival": [arrival]}))
    belt = ad.set_index("store_id")["sales_total"]
    ho = _o(v, hid)
    last_h = int(np.ceil((pd.Timestamp(ho["exit_date"]) - pd.Timestamp(ho["launch_date"])).days / 7))
    c4 = story.store_table(v.t, v.cw, hid, DECISION_H + 1).set_index("store_id")["sales"]
    cs = story.store_table(v.t, v.cw, hid, last_h + 1).set_index("store_id")["sales"]
    print(f"  these stores' sales rank in the chain (1 = the most): belt from launch to the arrival week ({s(len(belt))} "
          f"carrying stores); jacket from launch to Monday {DECISION_H + 1} ({s(len(c4))} stores) and the whole season "
          f"(launch → exit, {s(len(cs))} stores)")
    for m in late["stores"]:
        i = m["store_id"]
        rk, _ = _rank(belt, i)
        c_ = (f"jacket no. {s(_rank(c4, i)[0])} ({s(c4[i])} units) / no. {s(_rank(cs, i)[0])} ({s(cs[i])} units)"
              if i in c4.index and i in cs.index else "did not carry the jacket")
        print(f"    {m['name']}: belt no. {s(rk)} ({s(belt[i])} units); {c_}")


def story_section(v: DataA, checks: list) -> None:
    heading("STORY (article 1) — The Third Monday")
    o = v.sm
    hit, late = o["hit"], o["late"]
    _supply_summary(v)

    sub("Scene choice (story_select; spec §6)")
    hf, lf = story_select.hit_flags(v.f), story_select.late_flags(v.f)
    print("  hit funnel: " + " → ".join(f"{a} {s(n)}" for a, n in story_select.funnel(hf)))
    print("  late funnel: " + " → ".join(f"{a} {s(n)}" for a, n in story_select.funnel(lf)))
    print(f"  choice: hit {hit['option_id']}, late {late['option_id']}; criteria relaxed: hit "
          f"{o['relaxed']['hit'] or 'none'}, late {o['relaxed']['late'] or 'none'}")

    sub(f"Hit — {product_name(hit['model_name'])} {hit['colour']}")
    _scene_summary(v, "hit", hit)
    _rpt_line(v, hit)
    ho = _o(v, hit["option_id"])
    e_md = v.lrn.curves[STORY_SEASON][("adjusted", "markdown")]
    e_exit = v.lrn.curves[STORY_SEASON][("adjusted", "exit")]
    d = int(ho["wave"])
    arrival_plan = DECISION_H + int(ho["repeat_order_weeks"])
    arrival = hit["rpt"]["delivery_h"]
    print(f"  curve ({STORY_SEASON} adjusted, wave {d}): share left at the planned arrival (launch + {arrival_plan} weeks): "
          f"of the demand to markdown {y(e_md.remaining((d,), arrival_plan))}, of the demand to exit "
          f"{y(e_exit.remaining((d,), arrival_plan))}; at the actual arrival (+{s(arrival, 1)} weeks) "
          f"{y(e_md.remaining((d,), arrival))} / {y(e_exit.remaining((d,), arrival))}")

    sub(f"Hit — store table on Monday {DECISION_H} ({d_(_mon(ho, DECISION_H))} morning; the scene's stores)")
    mt3 = _store_table(v, hit["option_id"], DECISION_H, v.story.stores["hit"])
    _out_of_stock_comparison(mt3[mt3["store_id"].isin(v.story.stores["hit"])])

    sub(f"Hit — Monday {DECISION_H + 1} ({d_(_mon(ho, DECISION_H + 1))} morning; a week later), the 5 best-selling stores")
    p = v.panel[v.panel["option_id"] == hit["option_id"]].set_index("h")
    x4 = p.loc[p.index < DECISION_H + 1, "sales"].sum()
    print(f"  sales in {DECISION_H + 1} weeks {s(x4)} (sales / initial buy {y(share(x4, hit['initial_buy']))}); DC "
          f"{s(p.loc[DECISION_H + 1, 'dc_stock'])}, store stock {s(p.loc[DECISION_H + 1, 'store_stock'])}, in-stock stores "
          f"{s(p.loc[DECISION_H + 1, 'in_stock_stores'])}/{s(p.loc[DECISION_H + 1, 'carrying_stores'])} (stores that "
          f"received goods in the season {s(p.loc[DECISION_H + 1, 'carrying_stores'])}; initial allocation to "
          f"{s(hit['carrying_stores'])} stores)")
    mt4 = _store_table(v, hit["option_id"], DECISION_H + 1, None, 5)
    _out_of_stock_comparison(mt4.head(5))

    sub("Hit — true demand and lost sales in the chain [referee]")
    hg = _weekly_truth(v, hit["option_id"])
    for hh_ in (DECISION_H, DECISION_H + 1):
        g = hg.loc[(hg.index >= 0) & (hg.index < hh_)]
        xs = p.loc[p.index < hh_, "sales"].sum()
        print(f"  first {hh_} weeks: sales {s(g['sales'].sum())} (taken as a substitute from other products "
              f"{s(g['substitute_received'].sum())}; own sales {s(g['own_sales'].sum())}) + unmet demand "
              f"{s(g['unmet_demand'].sum())} = true demand {s(g['demand'].sum())}; of the unmet demand permanent loss "
              f"{s(g['permanent_loss'].sum())}, substituted to other products {s(g['substituted'].sum())}; in stores "
              f"{s(g['unmet_store'].sum())}")
        checks.append((f"hit first {hh_} weeks: own sales + unmet demand = true demand (referee)",
                       g["own_sales"].sum() + g["unmet_demand"].sum() == g["demand"].sum()))
        checks.append((f"hit first {hh_} weeks: sales = option panel sales", g["sales"].sum() == xs))

    sub("The hit's end — weekly path (h: sales / true demand / unmet demand / arrived at stores / "
        "DC / in-stock stores)")
    last_h = int(p.index.max())
    for w in range(0, min(int(np.ceil(arrival)) + 5, last_h + 1)):
        gh = hg.loc[w] if w in hg.index else pd.Series(0.0, index=hg.columns)
        print(f"    h={w:2d}  {s(p.loc[w, 'sales']):>6s} / {s(gh['demand']):>6s} / {s(gh['unmet_demand']):>6s} / "
              f"{s(p.loc[w, 'store_arrivals']):>6s} / {s(p.loc[w, 'dc_stock']):>6s} / "
              f"{s(p.loc[w, 'in_stock_stores'])}/{s(p.loc[w, 'carrying_stores'])}")
    between = hg.loc[(hg.index >= DECISION_H) & (hg.index < int(np.floor(arrival)))]
    print(f"  from the order week (h={DECISION_H}) to the arrival week (h={int(np.floor(arrival))}) "
          f"{len(between)} weeks: unmet demand {s(between['unmet_demand'].sum())} (permanent {s(between['permanent_loss'].sum())}, "
          f"substituted {s(between['substituted'].sum())}), true demand {s(between['demand'].sum())}, sales "
          f"{s(p.loc[(p.index >= DECISION_H) & (p.index < int(np.floor(arrival))), 'sales'].sum())}")
    gr = v.truth.set_index("option_id").loc[hit["option_id"]]
    total = hit["initial_buy"] + hit["rpt"]["units"]
    print(f"  [referee] season (launch → markdown) true demand {s(gr['true_to_markdown'])} = "
          f"{s(ratio(gr['true_to_markdown'], ho['season_plan']), 2)} × the plan; initial buy + RPT = {s(hit['initial_buy'])} + "
          f"{s(hit['rpt']['units'])} = {s(total)} (share of the true demand {y(share(total, gr['true_to_markdown']))})")
    sz = hg.loc[(hg.index >= 0) & (hg.index < int(np.ceil(ho['selling_weeks'])))]
    print(f"  [referee] launch → markdown unmet demand {s(sz['unmet_demand'].sum())} (permanent "
          f"{s(sz['permanent_loss'].sum())}, substituted {s(sz['substituted'].sum())})")

    sub(f"Late — {product_name(late['model_name'])} {late['colour']} (the scene of article 6)")
    _scene_summary(v, "late", late)
    _rpt_line(v, late)
    lo = _o(v, late["option_id"])
    d = int(lo["wave"])
    lp_ = round(late["rpt"]["order_h"]) + int(lo["repeat_order_weeks"])
    bk = v.f.set_index("option_id").loc[late["option_id"], "banu_d_profit"]
    print(f"  [game runs] Banu's RPT on this option, profit difference against no RPT {try_(bk)} (R9: a harmful RPT; "
          f"Banu / a against no RPT, the same demand)")
    print(f"  curve ({STORY_SEASON} adjusted, wave {d}): at the planned arrival (launch + "
          f"{lp_} weeks) left to markdown {y(e_md.remaining((d,), lp_))}, "
          f"left to exit {y(e_exit.remaining((d,), lp_))}; at the actual arrival (+"
          f"{s(late['rpt']['delivery_h'], 1)} weeks) {y(e_md.remaining((d,), late['rpt']['delivery_h']))} / "
          f"{y(e_exit.remaining((d,), late['rpt']['delivery_h']))}")
    print("  the best sellers since launch that were empty in the arrival week (stock / sales of the last 28 days / "
          "sales since launch):")
    for m in late["stores"]:
        print(f"    {m['name']} ({m['type']}): {s(m['stock'])} / {s(m['sales_28'])} / {s(m['sales_total'])}")
    _store_ranks(v, hit, late)
    lp = v.panel[v.panel["option_id"] == late["option_id"]].set_index("h")
    lh = _weekly_truth(v, late["option_id"])
    print(f"  weekly path (h: sales / true demand / unmet demand / arrived at stores / DC / in-stock stores ÷ "
          f"stores that received goods in the season; initial allocation to {s(late['carrying_stores'])} stores, carrying "
          f"in the arrival week {s(late['rpt']['arrival_carrying'])}):")
    la = late["rpt"]["delivery_h"]
    for w in range(max(int(np.floor(la)) - 2, 0), int(lp.index.max()) + 1):
        x = lh.loc[w] if w in lh.index else pd.Series(0.0, index=lh.columns)
        print(f"    h={w:2d}  {s(lp.loc[w, 'sales']):>6s} / {s(x['demand']):>6s} / {s(x['unmet_demand']):>6s} / "
              f"{s(lp.loc[w, 'store_arrivals']):>6s} / {s(lp.loc[w, 'dc_stock']):>6s} / "
              f"{s(lp.loc[w, 'in_stock_stores'])}/{s(lp.loc[w, 'carrying_stores'])}")

    sub("Veli's memory — the fate of Banu's RPTs (the published world, FIFO)")
    for G in (PREVIOUS_SEASON[STORY_SEASON], STORY_SEASON):
        fa = v.fate[G]
        r = v.rpt_pub[v.rpt_pub["season_code"] == G]
        entered = fa["rpt_in"].sum()
        print(f"  {G}: {s(len(fa))} options with {s(len(r))} RPTs, ordered {s(fa['rpt'].sum())} units, quality rejection "
              f"{s(fa['rejected'].sum())}, entered the DC {s(entered)}")
        print(f"    in the DC on the exit morning {s(fa['rpt_dc_at_exit'].sum())} ({y(share(fa['rpt_dc_at_exit'].sum(), entered))}); "
              f"left the DC before exit {s(fa['rpt_to_exit'].sum())} ({y(share(fa['rpt_to_exit'].sum(), entered))}; "
              f"to stores {s(fa['rpt_to_stores_low'].sum())}–{s(fa['rpt_to_stores_high'].sum())})")
        print(f"    flowed to the outlet after exit {s(fa['rpt_to_outlet'].sum())} ({y(share(fa['rpt_to_outlet'].sum(), entered))}), "
              f"left in the DC at the end of the window {s(fa['rpt_dc_left'].sum())}")
        print(f"    RPTs arriving after the markdown start {s(r['after_markdown'].sum())} "
              f"({s(r.loc[r['after_markdown'], 'units'].sum())} units)")
        mm = r.merge(fa[["option_id", "rpt_dc_at_exit", "rpt_in"]], on="option_id")
        for m in ORIGINS:
            g = mm[mm["origin"] == m]
            if g.empty:
                continue
            print(f"    {m:9s}: {s(len(g))} RPTs, {s(g['units'].sum())} units; arrived late {s(g['after_markdown'].sum())}; "
                  f"in the DC at exit {s(g['rpt_dc_at_exit'].sum())} ({y(share(g['rpt_dc_at_exit'].sum(), g['rpt_in'].sum()))})")
        checks += fifo_checks(fa, f"published {G}")

    sub("How many questions in a season")
    for G in (STORY_SEASON, PREVIOUS_SEASON[STORY_SEASON]):
        c = _col(v, G)
        n_h = rule_mondays()
        r = v.rpt_pub[v.rpt_pub["season_code"] == G]
        gr = v.truth.merge(c[["option_id", "season_plan", "origin"]], on="option_id")
        rt = gr["true_to_markdown"] / gr["season_plan"]
        hits = gr[rt >= HIT_THRESHOLD]
        rpt_opt = set(r["option_id"])
        print(f"  {G} Collection: {s(c['model_code'].nunique())} models, {s(len(c))} options × {n_h} decision "
              f"Mondays (launch + 3…6 weeks) = {s(len(c) * n_h)} questions; with weeks 2…6 "
              f"{s(len(c) * len(WEEKS))}")
        print("    options by origin: " + ", ".join(f"{m} {s((c['origin'] == m).sum())}" for m in ORIGINS))
        print(f"    Banu's RPTs: {s(len(r))} ({s(len(rpt_opt))} options), {s(r['units'].sum())} units; arriving after the "
              f"markdown start {s(r['after_markdown'].sum())}")
        print(f"    [referee + plan] hit options (true / plan ≥ {s(HIT_THRESHOLD, 1)}): {s(len(hits))}; of them with an RPT "
              f"{s(hits['option_id'].isin(rpt_opt).sum())}; with an RPT but not a hit "
              f"{s(len(rpt_opt - set(hits['option_id'])))}")
        print(f"    true / plan distribution: median {s(rt.median(), 2)}, 90th percentile {s(rt.quantile(0.9), 2)}, "
              f"largest {s(rt.max(), 2)}; at least 1.2 {s((rt >= 1.2).sum())}, at least 1 {s((rt >= 1).sum())}")
        q = c["initial_buy"] / c["season_plan"]
        print(f"    initial buy / plan: median {s(q.median(), 3)} ({y(q.median())}), smallest {s(q.min(), 3)}, largest "
              f"{s(q.max(), 3)}; options with an initial buy above the plan {s((q > 1).sum())}")


def rule_mondays() -> int:
    """The number of Mondays Banu's rule looks at (3…6)."""
    from repeat_order import quantity
    return quantity.RPT_LAST_WEEK - quantity.RPT_FIRST_WEEK + 1


# ---------------------------------------------------------------------------
# DECISION (article 2)
# ---------------------------------------------------------------------------

def decision_section(v: DataA, checks: list) -> None:
    heading("DECISION (article 2) — How the RPT decision is made")
    c = _col(v, STORY_SEASON)
    print(f"  {STORY_SEASON} Collection {s(len(c))} options; products looked at each Monday (in the launch + 3…6 weeks "
          f"window) per wave {s(c.groupby('wave').size().min())}–{s(c.groupby('wave').size().max())}")
    sub("Life-cycle curve: the share k_h of the first h weeks in the demand to markdown (adjusted; the raw curve in brackets)")
    for G in GAME:
        e = v.lrn.curves[G][("adjusted", "markdown")]
        er = v.lrn.curves[G][("raw", "markdown")]
        print(f"  {G} curve (learning seasons {', '.join(e.seasons)}; adjusted with the decision-time Simple):")
        for d in (1, 2, 3):
            print(f"    wave {d}: " + ", ".join(f"k_{h} {y(e.k((d,), h))}" for h in (2, 3, 4, 6))
                  + f"   (raw: k_2 {y(er.k((d,), 2))}, k_3 {y(er.k((d,), 3))})")
    o = c.drop_duplicates("wave").set_index("wave")
    print("  weeks from launch to markdown: " + ", ".join(f"wave {d} {s(o.loc[d, 'selling_weeks'], 1)}" for d in (1, 2, 3)))

    sub("Suppliers")
    sup = v.t["supplier"]
    for _, r in sup.iterrows():
        print(f"  {r['supplier_id']} {r['name']:26s} {r['country']:10s} {r['origin']:9s} initial order "
              f"{s(r['initial_order_weeks'])} weeks before, RPT {s(r['repeat_order_weeks'])} weeks, MOQ {s(r['moq_per_option'])}")
    r = v.rpt_pub[v.rpt_pub["actual_delivery"].notna()].copy()
    r["deviation"] = (r["actual_delivery"] - r["planned_delivery"]).dt.days
    for m in ORIGINS:
        g = r[r["origin"] == m]
        if g.empty:
            continue
        print(f"  realised RPT delivery deviation (all published RPTs), {m}: mean {s(g['deviation'].mean(), 1)} "
              f"days, latest {s(g['deviation'].max())} days, earliest {s(g['deviation'].min())} days (n={s(len(g))})")
    tip = typical_lead_time(sup)

    sub(f"RPT ordered at launch + {DECISION_H} weeks: the curve left after arrival ({STORY_SEASON} curve, the origin's "
        f"median RPT lead time)")
    e_md = v.lrn.curves[STORY_SEASON][("adjusted", "markdown")]
    e_exit = v.lrn.curves[STORY_SEASON][("adjusted", "exit")]
    print(f"  {'wave':5s} {'origin':9s} {'L':>4s} {'arrival h':>9s} {'left to md':>12s} {'left to exit':>12s}")
    for d in (1, 2, 3):
        for m in ORIGINS:
            L = tip[m]
            gh = DECISION_H + L
            print(f"  {d:>5d} {m:9s} {sk(L):>4s} {sk(gh):>9s} {y(e_md.remaining((d,), gh)):>12s} "
                  f"{y(e_exit.remaining((d,), gh)):>12s}")
    print("  (left to md: the share of the launch → markdown demand after arrival; left to exit: of the launch → exit "
          "demand, markdown included)")
    sub("The curve left by order week (the story's two options, with their own RPT lead times)")
    for oid in (v.story.hit_option, v.story.late_option):
        oo = _o(v, oid)
        d, L = int(oo["wave"]), int(oo["repeat_order_weeks"])
        print(f"  {oid} (wave {d}, RPT {L} weeks): " + "; ".join(
            f"h={h} → arrival {h + L}: to markdown {y(e_md.remaining((d,), h + L))}, to exit {y(e_exit.remaining((d,), h + L))}"
            for h in WEEKS))

    sub("Decision-time Simple adjustment, hit (chain: store + online; the Lost Sales series' method)")
    hit = v.story.hit_option
    hg = _weekly_truth(v, hit)
    k = v.layer[STORY_SEASON]
    for h in (DECISION_H, DECISION_H + 1):
        r = k[(k["option_id"] == hit) & (k["h"] == h)].iloc[0]
        true = hg.loc[hg.index < h, "demand"].sum()
        raw, adj, gr = shown(shown(r["x"]) / h, 1), shown(shown(r["D"]) / h, 1), shown(shown(true) / h, 1)
        print(f"  h={h}: gross sales x {s(r['x'])}, demand adjusted with the decision-time Simple D {s(r['D'])} "
              f"(+{y(share(diff(r['x'], r['D']), r['x']))}); cell-days {s(r['cell_days'])}, in-stock or sold-out share "
              f"{y(r['in_stock_share'])}")
        print(f"       weekly: raw {s(raw, 1)}, adjusted {s(adj, 1)}, [referee] true {s(gr, 1)}; the gap the adjustment "
              f"closes ({s(adj, 1)} − {s(raw, 1)}) / ({s(gr, 1)} − {s(raw, 1)}) = "
              f"{y((adj - raw) / (gr - raw)) if gr != raw else '—'}")


# ---------------------------------------------------------------------------
# CENSORING (article 3)
# ---------------------------------------------------------------------------

SLICE_NAME = {"all": "all", "hit": "hits", "miss": "misses"}


def censoring_section(v: DataA, checks: list) -> None:
    heading("CENSORING (article 3) — How much more would it have sold")
    print("  Target: launch → markdown start true demand (referee: own sales + unmet demand; store + online).")
    print("  The estimate at the decision date: the days before the decision Monday, the decision-time Simple (shared library),")
    print("  multipliers from the seasons closed then. The curves from the seasons closed before the game season:")
    for G in GAME:
        print(f"    {G} ← {', '.join(v.lrn.curves[G][('adjusted', 'markdown')].seasons)}")
    print("  WAPE = Σ|error| / Σtrue; bias = Σerror / Σtrue; MAPE = the option mean.")

    sub("Hidden truth, game seasons (Collection, launch → markdown) [referee]")
    for G in GAME:
        c = _col(v, G)
        g = v.truth[v.truth["option_id"].isin(c["option_id"])]
        u = c.set_index("option_id")
        kk = v.unmet[v.unmet["option_id"].isin(c["option_id"])]
        kk = kk[kk["date"] < kk["option_id"].map(u["markdown_start"])]
        kk = kk[kk["date"] >= kk["option_id"].map(u["launch_date"])]
        onl = v.gg[v.gg["option_id"].isin(c["option_id"]) & (v.gg["store_id"] == source.ONLINE)]
        onl = onl[(onl["date"] < onl["option_id"].map(u["markdown_start"]))
                  & (onl["date"] >= onl["option_id"].map(u["launch_date"]))]
        top = g["true_to_markdown"].sum()
        print(f"  {G}: {s(len(c))} options, true demand {s(top)} (online {s(onl['demand'].sum())}, "
              f"{y(share(onl['demand'].sum(), top))}); unmet demand {s(kk['unmet_demand'].sum())} "
              f"({y(share(kk['unmet_demand'].sum(), top))}): permanent loss {s(kk['permanent_loss'].sum())}, substituted to "
              f"other products {s(kk['substituted'].sum())} ({y(share(kk['substituted'].sum(), kk['unmet_demand'].sum()))})")

    for G in GAME:
        tab = v.error[G]
        for slice_ in censoring.SLICES:
            tk = tab[tab["slice"] == slice_]
            if tk.empty:
                continue
            n = int(tk["n"].iloc[0])
            sub(f"{G} — {SLICE_NAME[slice_]} (n={n})")
            print(f"  {'layer':38s} " + " ".join(f"{'h=' + str(h):>21s}" for h in WEEKS))
            print(f"  {'':38s} " + " ".join(f"{'WAPE   bias   MAPE':>21s}" for _ in WEEKS))
            for lay in censoring.LAYERS + censoring.EXTRA_LAYERS + ("plan",):
                row = tk[tk["layer"] == lay].set_index("h")
                print(f"  {LAYER_NAME[lay]:38s} " + " ".join(
                    f"{y(row.loc[h, 'wape'], 1):>6s} {y(row.loc[h, 'bias'], 1):>7s} {y(row.loc[h, 'mape'], 0):>6s}"
                    for h in WEEKS))
            checks.append((f"error table {G} {slice_}: the same n in every layer",
                           bool(tk.groupby("h")["n"].nunique().max() == 1)))

    sub("The FRR counterpart (FRR 2001: forecast from the first two weeks 8%, buying committee 55%)")
    for G in GAME:
        tk = v.error[G][v.error[G]["slice"] == "all"].set_index(["layer", "h"])
        d2, p2, c2 = tk.loc[("d", 2), "wape"], tk.loc[("plan", 2), "wape"], tk.loc[("c", 2), "wape"]
        print(f"  {G}: at h=2 d {y(d2)}, the FRR rule (c) {y(c2)}, buyer plan {y(p2)}; d / plan = "
              f"{y(d2)} / {y(p2)} = {s(pct_ratio(d2, p2), 2)}; at h=3 d {y(tk.loc[('d', 3), 'wape'])}, "
              f"at h=6 d {y(tk.loc[('d', 6), 'wape'])}; the best of the four layers (a, b, c, d) at h=2 "
              f"{min(censoring.LAYERS, key=lambda k_: tk.loc[(k_, 2), 'wape'])}")

    sub("Layers on the story's options (season demand estimate, launch → markdown)")
    for oid in (v.story.hit_option, v.story.late_option):
        oo = _o(v, oid)
        g = v.truth.set_index("option_id").loc[oid]
        k = v.layer[STORY_SEASON]
        k = k[k["option_id"] == oid].set_index("h")
        print(f"  {oid} ({product_name(oo['model_name'])} {oo['colour']}, {oo['origin']}): [referee] true "
              f"{s(g['true_to_markdown'])}, plan {s(oo['season_plan'])}, initial buy {s(oo['initial_buy'])}")
        for h in WEEKS:
            r = k.loc[h]
            print(f"    h={h}: a {s(r['a']):>6s} · b {s(r['b']):>6s} · c {s(r['c']):>6s} · d {s(r['d']):>6s} · "
                  f"raw rate×weeks {s(r['a_rate']):>6s} · raw÷adj.curve {s(r['c_adj_curve']):>6s}   (x {s(r['x'])}, "
                  f"D {s(r['D'])}, k_raw {y(r['k_raw'])}, k_adj {y(r['k_adj'])}, in-stock share {y(r['in_stock_share'])}; "
                  f"d / true {s(ratio(r['d'], g['true_to_markdown']), 2)})")

    sub("In-stock or sold-out cell-day share (to the decision date), hit / miss options")
    for G in GAME:
        k = v.layer[G].merge(v.truth, on="option_id")
        k["hit"] = k["true_to_markdown"] / k["season_plan"] >= HIT_THRESHOLD
        for h in (3, 6):
            kh = k[k["h"] == h]
            print(f"  {G} h={h}: hits {y(kh.loc[kh['hit'], 'in_stock_share'].mean())} (n={s(kh['hit'].sum())}), "
                  f"misses {y(kh.loc[~kh['hit'], 'in_stock_share'].mean())}")

    sub("Curve shape: raw (censored sales) vs adjusted (Simple) vs true (referee), cumulative share k_h, %")
    for G in GAME:
        er = v.lrn.curves[G][("raw", "markdown")]
        ea = v.lrn.curves[G][("adjusted", "markdown")]
        et = v.curve_true[(G, "markdown")]
        print(f"  {G} (learning: {', '.join(ea.seasons)}; true: game season {G})")
        for d in (1, 2, 3):
            hs = range(1, 9)
            print(f"    wave {d} h:       " + " ".join(f"{h:>5d}" for h in hs))
            for name, e in (("raw", er), ("adjusted", ea), ("true", et)):
                print(f"      {name:12s}  " + " ".join(f"{s(100 * e.k((d,), h), 1):>5s}" for h in hs))
            fh = [diff(100 * ea.k((d,), h), 100 * er.k((d,), h), 1) for h in range(1, 7)]
            print("      raw − adjusted (points), h=1..6: " + " ".join(s(f_, 1) for f_ in fh)
                  + f"   largest {s(max(fh), 1)}")
        gp = v.curve_past_true[G]
        mae_a = np.mean([abs(ea.k((d,), h) - gp.k((d,), h)) for d in (1, 2, 3) for h in range(1, 7)])
        mae_r = np.mean([abs(er.k((d,), h) - gp.k((d,), h)) for d in (1, 2, 3) for h in range(1, 7)])
        mae_o = np.mean([abs(ea.k((d,), h) - et.k((d,), h)) for d in (1, 2, 3) for h in range(1, 7)])
        mae_or = np.mean([abs(er.k((d,), h) - et.k((d,), h)) for d in (1, 2, 3) for h in range(1, 7)])
        print(f"    mean absolute distance to the learning seasons' own true curve (h=1..6, three waves): "
              f"adjusted {s(100 * mae_a, 2)} points, raw {s(100 * mae_r, 2)} points")
        print(f"    to the game season's ({G}) true curve: adjusted {s(100 * mae_o, 2)} points, raw "
              f"{s(100 * mae_or, 2)} points")
        ye = v.curve_rebuilt[G]
        same = all(np.allclose(ye.shares[k_], ea.shares[k_]) for k_ in ea.shares) and set(ye.shares) == set(ea.shares)
        checks.append((f"the {G} adjusted curve built inside the report = the game's learnt one", same))

    sub("Grouping: wave only vs category × wave (adjusted), distance to the game season's true curve")
    for G in GAME:
        ea = v.lrn.curves[G][("adjusted", "markdown")]
        ec = v.curve_cat[G]
        gk = v.curve_cat_true[G]
        fd, fk = [], []
        for key in gk.shares:
            for h in range(1, 7):
                fd.append(abs(ea.k((key[1],), h) - gk.k(key, h)))
                fk.append(abs(ec.k(key, h) - gk.k(key, h)))
        print(f"  {G}: wave only {s(100 * np.mean(fd), 2)} points, category × wave {s(100 * np.mean(fk), 2)} points "
              f"({s(len(gk.shares))} groups; the game's curve: wave only)")


# ---------------------------------------------------------------------------
# NARRATIVE ASSUMPTIONS
# ---------------------------------------------------------------------------

def narrative_section(d_wape_h2: float, plan_wape_h2: float) -> None:
    """NARRATIVE ASSUMPTIONS: the articles' hand-set numbers (not from the data) and what follows from them."""
    v = NARRATIVE_ASSUMPTIONS
    print("\n=== NARRATIVE ASSUMPTIONS ===")
    print("  (the narrative's constants: not from the data; an assumption or the literature, with its source)")
    print(f"  meeting_time = {v['meeting_time']}  (assumption: the Monday meeting of article 1)")
    print(f"  frr_first_two_weeks_error = {y(v['frr_first_two_weeks_error'], 0)}  (literature: Fisher, Rajaram and "
          f"Raman {v['frr_year']}; the season forecast from the first two weeks' sales)")
    print(f"  frr_buying_committee_error = {y(v['frr_buying_committee_error'], 0)}  (literature: the same study; the "
          f"buying committee's pre-season forecast)")
    print(f"  frr_year = {v['frr_year']}")
    f_ = pct_ratio(v["frr_first_two_weeks_error"], v["frr_buying_committee_error"], 0)
    l_ = pct_ratio(d_wape_h2, plan_wape_h2)
    print(f"  derived: FRR's ratio {y(v['frr_first_two_weeks_error'], 0)} / {y(v['frr_buying_committee_error'], 0)} "
          f"= {s(f_, 2)}; Lumoda {STORY_SEASON} h=2, d / plan = {y(d_wape_h2)} / {y(plan_wape_h2)} = {s(l_, 2)} "
          f"(CENSORING section)")


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def a_checks(v: DataA) -> list[tuple[str, bool]]:
    """The conservation of the A inputs: the plan world's initial buy equals the published
    one, the true demand is not negative, the story's weekly sales total equals the
    decision morning's sales."""
    c = v.opt[(v.opt["line"] == "Collection") & v.opt["season_code"].isin(source.FULL_SEASONS)]
    d = [("the policy view's initial buy = the published initial buy (SS23…SS25 Collection)",
          bool((c["initial_buy"] == c["initial_buy_world"]).all())),
         ("plan positive (game seasons Collection)",
          bool((c.loc[c["season_code"].isin(GAME), "season_plan"] > 0).all())),
         ("referee true demand ≥ 0", bool((v.truth[["true_to_markdown", "true_to_exit"]] >= 0).all().all())),
         ("referee true demand: launch → exit ≥ launch → markdown",
          bool((v.truth["true_to_exit"] >= v.truth["true_to_markdown"]).all()))]
    for scene in ("hit", "late"):
        o = v.sm[scene]
        d.append((f"story {scene}: weekly sales total = decision morning sales",
                  sum(o["weekly_sales"]) == o["sold"]))
    return d


def body(va: DataA, vb) -> None:
    """Every section of the report, in order; conservation at the end (AssertionError if it fails)."""
    import report_b

    checks: list = a_checks(va)
    print("RPT series (Repeat Order) — v4 report. Sources: the published v4 tables, the engine's policy view "
          "(plan), the referee (the published world's truth), game runs (output/runs), paths (output/paths.json).")
    story_section(va, checks)
    decision_section(va, checks)
    censoring_section(va, checks)
    report_b.candidate_section(va, vb, checks)
    report_b.quantity_section(va, vb, checks)
    report_b.result_section(va, vb, checks)
    report_b.paths_section(va, vb, checks)
    tk = va.error[STORY_SEASON][va.error[STORY_SEASON]["slice"] == "all"].set_index(["layer", "h"])
    narrative_section(tk.loc[("d", 2), "wape"], tk.loc[("plan", 2), "wape"])
    n = conservation(checks)
    print("\n=== CONSERVATION ===")
    print(f"  {n} checks held (FIFO buckets = RPT entered, Σ option = season summary, recovered = permanent + "
          f"substituted, wasted ≤ entered ≤ ordered, the report's curve = the game's curve, plan world = published "
          f"initial buy, paths.json path 0 = game runs, Banu's arm = published RPTs)")


def main(argv: list[str] | None = None) -> int:
    a = _parse(argv)
    missing = referee_missing(a.referee)
    if missing:
        for m in missing:
            print(m, file=sys.stderr)
        return 1
    import report_b

    force = story_select.parse_choice(a.story) if a.story else None
    # Inputs: the substeps' progress lines must not dirty stdout (to stderr)
    with contextlib.redirect_stdout(sys.stderr):
        va = prepare_a(a.referee, force)
        vb = report_b.prepare_b(va)
    code, text = buffered(lambda: body(va, vb))
    if code:
        return code
    sys.stdout.write(text)
    runs = vb.cache_state()
    print(f"run cache: {sum(runs.values())}/{len(runs)} runs read from the cache"
          + ("" if all(runs.values()) else f"; run again: {[k for k, b in runs.items() if not b]}"),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
