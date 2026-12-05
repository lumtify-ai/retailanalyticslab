"""EVERY published number of the Initial Allocation series (6 articles, `/allocation/initial-allocation/`)
is printed here (v4).

    cd cases\\initial-allocation
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft     # a format check before the grid has finished

Standing rule: a number is added here before it enters an article; the shared number check
(`python -m retail_analytics.number_check --articles
../../site/src/content/article/allocation/initial-allocation --report output/report.txt`) checks
that every number in the articles appears in this output. Numbers are printed in English
(thousands comma, decimal point, `12.3%`, `−0.32`, money as `TRY 12,503`). Invented numbers are
forbidden; hand-set narrative values are only in NARRATIVE ASSUMPTIONS. The report prints
calendar dates (traceability); the articles print no dates or years, they speak relative to
the season.

Sections (`SECTIONS`, in this order; spec §5). Each headline question (spec §4.6) is a single
`QUESTION n · …` line in its section (the answer from the printed values; the direction words
from the sign):

    DATA                  scale (waves, options, stores), initial buy, packs, the candidate set, U
    RULE                  Lumoda's plan share, the extreme cells (sitting / fast sell-out), the
                          engine's clipping
    CALIBRATION           SS24: the WAPE choices without runs, the uncertainty measure, the cap
                          and γ simulation
    PATH 0                every metric of every run; the share block compared (QUESTION 1, 2)
    PATHS                 5 demand paths: min / median / max, "ahead on how many paths"
    CAP                   the coverage cap on / off (QUESTION 3)
    FIXED SCHEDULE        the allocation's direct effect ↔ the RPT and markdown reaction (QUESTION 8)
    HOLD-BACK             hold-back × share source × replenishment, online (QUESTION 4)
    STRATEGY              hold-back by uncertainty ↔ a fixed t = 30% (QUESTION 5)
    ACCURACY              share WAPE, sitting / fast sell-out cells, where the cap binds
    SIZES                 size mismatch (QUESTION 6), what stays in the DC size by size (QUESTION 7)
    STORY                 the scene, the plan, the arm's decision, the alternative, the ladder
    DEMO                  12 combinations
    CLUSTER               the cluster share arms (Store Clustering QUESTION 7): calibration without
                          runs, the clusters, path 0, the paths; a `CLUSTER QUESTION 7 · …` line
                          (apart from Initial Allocation's QUESTION 1–8)
    NARRATIVE ASSUMPTIONS
    CONSERVATION

The report is first written to a buffer; if the conservation checks fail or an input is
missing (a run not in the cache, a record not written with today's code, a grid point not
measured) not a single line goes to stdout, the message goes to stderr, exit code 1.
`--draft` passes over the lines that rest on a missing input with "[missing: …]" and lists them
at the end (exit code 2; this output cannot be a source for the articles). Every difference,
ratio and intermediate value printed is computed from the printed operands (`shown`, `diff`,
`ratio`); a one-decimal difference is the two-decimal difference rounded once (`diff1`, Rulings
R50 and R53: one value for one quantity). Measured time is not printed: two runs with the same
input are byte for byte the same. The inputs are in `report_b.py` (it does not run the engine;
from the cache).

The English report has the Turkish report's lines in the same order and the same numbers in
each line in the same order; `tests/test_parity.py` compares them. Every list the report sorts
by run name sorts by the run's Turkish name (`ordering.run_key`).

Reading notes (Ruling R43): the "best" arm is chosen from the share block's uncapped lookalike
and forecast arms (the same goods); the hold-back axis, the uncertainty arm's base and the demo
are built with this uncapped arm. The best's choice, hold-back and strategy are measured on SS25,
that is in-sample: the report prints them as measurements, not as out-of-sample decisions. The
cap's effect is split with the matched hold-back runs (capped ↔ matched = the cap's way of
allocating, matched ↔ t 0 = holding back in the DC). The uncertainty γ was chosen in the
calibration season with a capped base (a note in STRATEGY). `markdown_try` is the gross
markdown amount, `gross_profit_try` net sales − cost of goods: the two are not added.
"""

import argparse
import contextlib
import io
import statistics
import sys
import warnings
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

import report_b
from initial_allocation import constants, game, ordering
from report_b import Missing

warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)

# The hand-set values of the story (article 1): not from the data. A change of value is written
# to the decision log.
NARRATIVE_ASSUMPTIONS = {
    "call_day": "the day the two stores call Veli: the fourth Monday after arrival (the day the "
                "overflowing store's 28-day window ends)",
}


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
    """A percentage, x a ratio: 0.123 → 12.3%; negative → −3.2%."""
    if _none(x):
        return "—"
    return pct(100 * float(x), decimals)


def pct(x, decimals: int = 1) -> str:
    """A percentage, x already a percentage: 65.102 → 65.1%."""
    if _none(x):
        return "—"
    body = s(abs(float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def signed(x, decimals: int = 0) -> str:
    """A signed number: +1.23 · −0.32 · 0.00."""
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def try_(x, decimals: int = 0) -> str:
    """A TRY amount: TRY 49,133,132."""
    return "—" if _none(x) else f"TRY {s(x, decimals)}"


def shown(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints."""
    return float(f"{float(x):.{decimals}f}")


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` places."""
    return shown(shown(b, decimals) - shown(a, decimals), decimals)


def one_decimal(x2) -> float:
    """A two-decimal value rounded once, half away from zero: +0.95 → +1.0, −0.35 → −0.4 (in
    decimal arithmetic; without binary floating point's 0.95 → 0.9 slip)."""
    return float(Decimal(f"{float(x2):.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def diff1(a, b) -> float:
    """b − a, one decimal: the two-decimal difference (`diff(a, b, 2)`) rounded once (Rulings R50,
    R53). The two-decimal and the one-decimal form of one quantity are one value in the report; it
    is not the difference of one-decimal levels."""
    return one_decimal(diff(a, b, 2))


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a / b, both as printed."""
    den = shown(b, decimals_b)
    return shown(a, decimals_a) / den if den else None


def direction(a, b, higher_is_better: bool, decimals: int) -> str:
    """a's direction against b, from the printed values: "ahead" | "behind" | "level"."""
    d = diff(b, a, decimals)
    if d == 0:
        return "level"
    return "ahead" if (d > 0) == higher_is_better else "behind"


def closed_share(arm, lumoda, oracle, decimals: int) -> float | None:
    """The share of the gap between the oracle and Lumoda the arm closes: (arm − lumoda) ÷
    (oracle − lumoda), from the values printed with `decimals` places (two decimals for
    availability, R53); None if there is no gap to close."""
    den = diff(lumoda, oracle, decimals)
    return diff(lumoda, arm, decimals) / den if den else None


def path_diffs(a: list, b: list, decimals: int) -> dict:
    """a − b per path (from the printed values), its median and the counts by direction."""
    f = [diff(bb, aa, decimals) for aa, bb in zip(a, b)]
    return {"diffs": f, "median": shown(statistics.median(f), decimals), "positive": sum(v > 0 for v in f),
            "negative": sum(v < 0 for v in f), "n": len(f)}


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def question(n: int, text: str) -> None:
    print(f"QUESTION {n} · {text}")


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text) or, if a conservation check fails, (1, "")
    and the message on stderr."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; those that fail raise an AssertionError with their names. Returns:
    the number of checks."""
    if not checks:
        raise AssertionError("conservation: no checks at all")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------

def R(v, name: str) -> dict:
    """The record of a measured run that is valid in the cache; otherwise `Missing`."""
    if name not in v.valid:
        raise Missing(name)
    return v.game["runs"][name]


def M(v, name: str) -> dict:
    return R(v, name)["metrics"]


def share_arms(v) -> dict[str, str]:
    """The share block's main arms that ship the same goods (t = 0, reactive RPT and markdown;
    Ruling R43: lookalike and forecast uncapped): short name → run."""
    return {"lumoda": "lumoda", "equal": "share_equal", "lookalike": "share_lookalike_uncapped",
            "forecast": "share_forecast_uncapped", "oracle": "share_oracle"}


def share_counterpart(v, name: str) -> str:
    """The run's (e.g. a fixed-schedule run's) reactive share block counterpart: the same arm and
    the same cap."""
    c = R(v, name)["resolution"]
    if c["arm"] == "lumoda":
        return "lumoda"
    if c["arm"] in ("lookalike", "forecast"):
        return f"share_{c['arm']}_{'capped' if c['cap'] else 'uncapped'}"
    return f"share_{c['arm']}"


def oracle_measured(v, name: str = "share_oracle") -> bool:
    """Did the oracle's independence assumption (spec §0/11, §10) hold in this run."""
    return bool((v.independence or {}).get(name))


SHARE_ROWS = (("lumoda", "lumoda"), ("equal", "share_equal"), ("lookalike capped", "share_lookalike_capped"),
              ("lookalike uncapped", "share_lookalike_uncapped"), ("forecast capped", "share_forecast_capped"),
              ("forecast uncapped", "share_forecast_uncapped"), ("oracle", "share_oracle"))


def share_rows(v) -> list[tuple[str, str]]:
    """The share block's seven runs (capped and uncapped); the oracle drops out if it cannot be
    measured."""
    return [(lb, name) for lb, name in SHARE_ROWS if name != "share_oracle" or oracle_measured(v)]


def choice_name(v) -> str:
    if not v.choice:
        raise Missing("choice.json")
    return v.choice["name"]


FORMAT = {  # metric → (kind, decimals): y percentage, s number, t TRY
    "availability": ("y", 2), "availability_first4": ("y", 2), "demand_units": ("s", 0), "sales_units": ("s", 0),
    "lost_sales_rate": ("y", 2), "substitution_share": ("y", 1), "permanent_loss_rate": ("y", 2),
    "total_goods": ("s", 0), "rpt_units": ("s", 0), "initial_allocation_units": ("s", 0),
    "replenishment_units": ("s", 0), "manual_transfer_units": ("s", 0), "leftover_store_units": ("s", 0),
    "leftover_dc_units": ("s", 0), "leftover_dc_extra_units": ("s", 0), "season_end_leftover_pct": ("y", 2),
    "full_price_str": ("y", 2), "markdown_try": ("t", 0), "markdown_try_physical": ("t", 0),
    "markdown_try_online": ("t", 0), "gross_profit_try": ("t", 0), "gross_profit_try_physical": ("t", 0),
    "gross_profit_try_online": ("t", 0), "online_sales": ("s", 0),
    "share_wape": ("s", 3), "initial_cells": ("s", 0), "sitting_cells": ("s", 0), "fast_sellout_cells": ("s", 0),
    "clipped_units": ("s", 0), "cap_binding": ("s", 0), "cap_left_units": ("s", 0),
    "options_without_candidates": ("s", 0),
    "in_stock_pair_days": ("s", 0), "broken_pair_share_pct": ("y", 1), "size_loss_share": ("y", 1),
    "sold_out_cell_pct": ("y", 1),
    **{f"{a}_{b}": ("y", 1) for a in ("left_in_dc_size", "left_from_buy_size", "first_sold_out_size")
       for b in range(1, 6)},
}
METRIC_ORDER = tuple(FORMAT)
DECIMALS = {a: n for a, (_, n) in FORMAT.items()}
HIGHER_IS_BETTER = {"availability": True, "availability_first4": True, "lost_sales_rate": False,
                    "season_end_leftover_pct": False, "full_price_str": True, "markdown_try": False,
                    "gross_profit_try": True, "share_wape": False}
# The columns of the comparison tables (metric, heading, decimals)
COMPARE = (("availability", "avail.", 2), ("availability_first4", "first 4 wk", 2), ("lost_sales_rate", "lost", 2),
           ("full_price_str", "FP STR", 2), ("season_end_leftover_pct", "leftover", 2),
           ("markdown_try", "markdown TRY", 0), ("gross_profit_try", "gr. profit TRY", 0), ("share_wape", "WAPE", 3))
GOODS = (("initial_allocation_units", "initial alloc."), ("rpt_units", "RPT"), ("total_goods", "total goods"),
         ("replenishment_units", "replenishment"), ("leftover_store_units", "left in stores"),
         ("leftover_dc_units", "left in DC"), ("online_sales", "online sales"))


def fmt(name: str, x) -> str:
    kind, n = FORMAT.get(name, ("s", 2))
    return pct(x, n) if kind == "y" else try_(x, n) if kind == "t" else s(x, n)


def arm_text(e: dict) -> str:
    """The run's resolved definition (game.json `resolution`) in readable form."""
    c = e.get("resolution", {})
    arm = c.get("arm", "?")
    part = [arm + (f" (base {c['base']})" if c.get("base") else "")]
    if arm in ("lookalike", "forecast") or c.get("base") in ("lookalike", "forecast"):
        part.append("capped" if c.get("cap") else "uncapped")
    part.append("t per option (t̄ 30%)" if c.get("hold") is None else f"t {pct(100 * c['hold'], 0)}")
    part.append("replenishment ros" if c.get("repl") == "ros" else "replenishment Lumoda")
    part.append("fixed schedule" if c.get("schedule") else "reactive RPT and markdown")
    if c.get("path"):
        part.append(f"path {c['path']}")
    return " · ".join(part)


def _compare_table(v, rows: list[tuple[str, str]], metrics=COMPARE, width: int = 26) -> None:
    print(f"  {'arm':<{width}}" + "".join(f"{h:>15}" for _, h, _ in metrics))
    for label, name in rows:
        o = M(v, name)
        print(f"  {label:<{width}}" + "".join(
            f"{(pct(o[m], n) if FORMAT[m][0] == 'y' else s(o[m], n)):>15}" for m, _, n in metrics))


def _goods_table(v, rows: list[tuple[str, str]], width: int = 26) -> None:
    print(f"  {'arm':<{width}}" + "".join(f"{h:>15}" for _, h in GOODS))
    for label, name in rows:
        o = M(v, name)
        print(f"  {label:<{width}}" + "".join(f"{s(o[m]):>15}" for m, _ in GOODS))


def _diff_line(v, a: str, c: str, metrics=COMPARE) -> str:
    """c − a, from the printed values."""
    oa, oc = M(v, a), M(v, c)
    return " · ".join(f"{h} {signed(diff(oa[m], oc[m], n), n)}" for m, h, n in metrics)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def data_section(v, ek) -> None:
    pb = v.published
    print(f"Source: the published v4 tables (= the `lumoda` run, the equivalence test); game season "
          f"{constants.GAME_SEASON}, line {constants.LINE}. The initial allocation goes to the physical stores only "
          f"(Mall, High Street); online sells from the DC.")
    sub("waves")
    launch = pb["launch"].set_index("wave")
    d = pb["waves"]
    for _, r in d.iterrows():
        ln = launch.loc[int(r["wave"])]
        print(f"  wave {s(r['wave'])}: launch {pd.Timestamp(ln['launch_date']).date()} · {s(r['options'])} options · "
              f"initial buy (initial order) {s(r['initial_buy'])} units ({s(r['delivered'])} delivered) · initial "
              f"allocation {s(r['initial_allocation'])} units ({y(ratio(r['initial_allocation'], r['initial_buy']))} "
              f"of the initial buy)")
    tot = {a: int(d[a].sum()) for a in ("options", "initial_buy", "delivered", "initial_allocation")}
    print(f"  total: {s(tot['options'])} options · initial buy {s(tot['initial_buy'])} units ({s(tot['delivered'])} "
          f"delivered) · initial allocation {s(tot['initial_allocation'])} units "
          f"({y(ratio(tot['initial_allocation'], tot['initial_buy']))} of the initial buy; "
          f"{s(ratio(tot['initial_allocation'], tot['options']))} units per option on average)")
    first = launch.iloc[0]
    print(f"  markdown start {pd.Timestamp(first['markdown_start']).date()}, exit (outlet transfer) "
          f"{pd.Timestamp(first['exit_date']).date()}; the early window runs {s(constants.EARLY_DAYS)} days from "
          f"launch and is cut at the latest {s(constants.EARLY_CUTOFF_DAYS)} days before markdown")
    sub("stores")
    m = pb["stores"]
    ist = int(m["istanbul"].sum())
    print(f"  physical stores receiving an initial allocation {s(len(m))}: Istanbul (Ali) {s(ist)}, Anatolia (Veli) "
          f"{s(len(m) - ist)}; the option sent to the most stores went to {s(d['most_stores'].max())} stores")
    sub("packs and sizes")
    content: dict[str, list[str]] = {}
    packs = pb["packs"]
    # the size sets in the Turkish order (the Turkish groupby sorted the Turkish names)
    for size_set in ordering.sort_values(packs["size_set"].astype(str), "size_set"):
        g = packs[(packs["size_set"].astype(str) == size_set).to_numpy()]
        content.setdefault(f"{'-'.join(s(x) for x in g['units'])} = {s(g['units'].sum())} units", []).append(str(size_set))
    for c, sets in content.items():
        print(f"  pack {c}: {', '.join(sets)}")
    bd = pb["size_units"]
    total_b = int(bd["units"].sum())
    print(f"  the size shares of the initial buy ({s(pb['five_size_options'])} five-size options, in size order): "
          + " / ".join(y(ratio(a, total_b)) for a in bd["units"]))
    print(f"  the pack's share of the smallest size: 1 / 7 = {y(1 / 7)} (in the initial buy "
          f"{y(ratio(int(bd['units'].iloc[0]), total_b))})")
    sub("Lumoda's rule, the shippable upper bound U, the candidate set")
    k = v.rule
    if k is None:
        raise Missing("lumoda / share_equal (rule)")
    print(f"  initial buy (a public field of the world, the rule's input): {s(k['initial_buy'])} units; pack units "
          f"{', '.join(s(x) for x in k['pack_units'])}")
    print(f"  rule: total packs = ⌊initial buy × {s(constants.LUMODA_INITIAL_SHARE, 2)} ÷ pack units⌋ → "
          f"{s(k['rule_packs'])} packs ({s(k['rule_units'])} units; {y(ratio(k['rule_units'], k['initial_buy']))} of "
          f"the initial buy)")
    print(f"  U = min(rule, the pack count of the narrowest size in the DC): {s(k['u_packs'])} packs ({s(k['u_units'])} "
          f"units); options where U is below the rule {s(k['u_binding'])} / {s(k['option'])} (quality rejects reduce "
          f"the DC)")
    print(f"  candidate set (Lumoda's candidate mask; the equal arm's log): {s(k['candidate_cells'])} (option, store) "
          f"cells; {s(k['candidate_stores_mean'], 1)} stores per option on average (at least "
          f"{s(k['candidate_stores_min'])}, at most {s(k['candidate_stores_max'])})")
    print(f"  decision: {s(k['option'])} options × on average {s(k['candidate_stores_mean'], 1)} stores × sizes = "
          f"{s(k['candidate_sku_cells'])} (store, SKU) quantities; before any sales are seen, one decision per wave")
    lo = M(v, "lumoda")
    ek += [("DATA: published initial allocation (physical) = the lumoda run's initial allocation",
            tot["initial_allocation"] == int(lo["initial_allocation_units"])),
           ("DATA: the waves' option total = the rule's option count", tot["options"] == k["option"]),
           ("DATA: what Lumoda shipped = rule − what the engine clipped", k["rule_units"] - k["clipped_units"]
            == int(lo["initial_allocation_units"])),
           ("DATA: U does not exceed the rule", k["u_above_rule"] == 0),
           ("DATA: what Lumoda shipped = U (t = 0)", int(lo["initial_allocation_units"]) == k["u_units"])]


def rule_section(v, ek) -> None:
    h, k = v.cells, v.rule
    if h is None or k is None:
        raise Missing("lumoda (rule cells)")
    lo = M(v, "lumoda")
    print("Lumoda's initial allocation: the option's total packs to the candidate stores, by the share of the sales target")
    print("in the store's plan (season × category), with the largest remainder. No coverage cap, no minimum display. Cell =")
    print("(option, physical store), initial units the initial allocation that arrived at the store; sales the positive sales rows from arrival (the same definition as the story choice).")
    n = len(h)
    sitting = int((h["sales_28"] < 0.20 * h["units"]).sum())
    fast = int((h["sales_14"] >= 0.80 * h["units"]).sum())
    print(f"  cells receiving an initial allocation {s(n)} · {s(n / h['option_id'].nunique(), 1)} stores per option on "
          f"average")
    print(f"  sitting (in 28 days < 20% of the initial units): {s(sitting)} ({y(ratio(sitting, n))}) · fast "
          f"sell-out (in 14 days ≥ 80%): {s(fast)} ({y(ratio(fast, n))})")
    r = float(np.corrcoef(h["units"], h["sales_28"])[0, 1])
    print(f"  correlation of the initial units with the 28-day sales (cells): {s(r, 2)}")
    top_mask = h.groupby("option_id")["units"].transform("max") == h["units"]
    top = h[top_mask].drop_duplicates("option_id")
    share = top["units"] / top["total"]
    print(f"  the share of the option's largest cell: median {y(share.median())}, highest {y(share.max())}; median "
          f"of the equal share (1 ÷ number of stores) {y((1 / top['store_count']).median())}")
    i = int(h["units"].to_numpy().argmax())
    r0 = h.iloc[i]
    print(f"  the largest cell: {r0['option_id']} {r0['name']} → {r0['store_name']} ({r0['store_id']}) {s(r0['units'])} "
          f"units (its share of the option {y(r0['units'] / r0['total'])}); in 28 days {s(r0['sales_28'])} sales "
          f"({y(ratio(r0['sales_28'], r0['units']))})")
    overflow = top[top["sales_28"] <= 0.10 * top["units"]]
    print(f"  cells that took the largest share and sold in 28 days ≤ 10%: in {s(len(overflow))} options (in Veli's "
          f"region {s(int(overflow['veli'].sum()))}); with plan rank 1–3 "
          f"{s(int(((overflow['plan_rank'] >= 1) & (overflow['plan_rank'] <= 3)).sum()))}")
    sub("the engine's clipping of Lumoda (the packs are fitted to the SKUs in the DC; quality rejects)")
    print(f"  clipped options {s(k['clipped_options'])} / {s(k['option'])} · (option, store) {s(k['clipped_cells'])} · "
          f"{s(k['clipped_packs'])} packs · {s(k['clipped_units'])} units "
          f"({y(ratio(k['clipped_units'], lo['initial_allocation_units']))} of what was shipped)")
    print("  the arms fit themselves to U: the engine does not clip the arms (a conservation check in every arm run)")
    ek += [("RULE: cell count = lumoda initial_cells", n == int(lo["initial_cells"])),
           ("RULE: sitting = lumoda sitting_cells", sitting == int(lo["sitting_cells"])),
           ("RULE: fast sell-out = lumoda fast_sellout_cells", fast == int(lo["fast_sellout_cells"])),
           ("RULE: clipped units = lumoda clipped_units", k["clipped_units"] == int(lo["clipped_units"]))]


def _hierarchy_text(d) -> str:
    return " × ".join(d) if d else "overall"


def calibration_section(v, ek) -> None:
    k = v.cal
    print(f"Season {k['season']} (closed, leak-free): decision day {k['decision_day']}; learning only from the seasons "
          f"closed on that day. The measure is the share WAPE: per option Σ|share − true share| ÷ 2 (the true share the "
          f"censoring-adjusted first 6 weeks'")
    print("demand), weighted by initial buy; 0 = the same shares, 1 = disjoint.")
    t = pd.DataFrame(k["offline"])
    sub("the choice without runs")
    for _, r in t[t["stage"] == "base"].iterrows():
        print(f"  {r['candidate']:<10} WAPE {s(r['wape'], 3)} ({s(r['n_option'])} options)")
    lk = t[t["stage"] == "lookalike"]
    print("  lookalike (minimum sample threshold): " + " · ".join(f"{s(r['min_count'])} → {s(r['wape'], 3)}"
                                                                for _, r in lk.iterrows()))
    print(f"  chosen min_count {s(k['min_count'])}; at the grid's edge: {', '.join(k.get('at_grid_edge') or []) or 'none'} "
          f"(a choice left at the edge; Ruling R25)")
    print("  lookalike hierarchy: " + " → ".join(_hierarchy_text(d) for d in k["hierarchy"]))
    fc = t[t["stage"] == "forecast"].sort_values("wape", kind="stable")
    for _, r in fc.head(4).iterrows():
        print(f"  forecast num_leaves {s(r['num_leaves'])} × min_child_samples {s(r['min_child_samples'])}: WAPE "
              f"{s(r['wape'], 3)}{' (chosen)' if r['chosen'] else ''}")
    fp = k["forecast_parameters"]
    print(f"  LightGBM (Poisson): {s(fp['num_leaves'])} leaves, {s(fp['n_estimators'])} trees, learning rate "
          f"{s(fp['learning_rate'], 2)}, at least {s(fp['min_child_samples'])} samples per leaf; source (the smaller "
          f"WAPE): {k['source']}")
    un = t[t["stage"] == "uncertainty"]
    print("  Spearman of the uncertainty measure with the source's WAPE: " + " · ".join(
        f"{r['candidate']} {s(r['spearman'], 3) if not _none(r['spearman']) else 'undefined'}" for _, r in un.iterrows())
        + f"; chosen {k['uncertainty_measure']}")
    sub("simulation (calibration season, path 0; availability / season-end leftover)")
    sm = pd.DataFrame(k["simulation"])
    for _, r in sm.iterrows():
        span = "" if _none(r.get("t_min")) else f" · t {s(r['t_min'], 2)}–{s(r['t_max'], 2)}"
        print(f"  {r['name']:<24} {pct(r['availability'], 2)} / {pct(r['season_end_leftover_pct'], 2)}{span}"
              f"{' (chosen)' if r['chosen'] else ''}")
    by = {r["name"]: r for _, r in sm.iterrows()}
    for arm in ("lookalike", "forecast"):
        a, c = by.get(f"cal_{arm}_uncapped"), by.get(f"cal_{arm}_capped")
        if a is not None and c is not None:
            print(f"  {arm}: capped − uncapped availability {signed(diff(a['availability'], c['availability'], 2), 2)} "
                  f"pts, leftover {signed(diff(a['season_end_leftover_pct'], c['season_end_leftover_pct'], 2), 2)} pts")
    print(f"  choice: cap {'on' if k['cap'] else 'off'}, the uncertainty arm's base {k['uncertainty_base']}, γ "
          f"{s(k['gamma'], 1)} (the availability range of the γs {s(k['gamma_availability_range_pts'], 2)} pts < "
          f"threshold {s(k['gamma_threshold_pts'], 1)}; chosen on the season-end leftover, leftover range "
          f"{s(k['gamma_leftover_range_pts'], 2)} pts)")
    print(f"  γ used in the game {s(v.game.get('uncertainty_gamma'), 1)} (0 if the measure's Spearman ≤ 0: a fixed "
          f"hold-back)")


def path0_section(v, ek) -> None:
    print("Every metric of every run (path 0 = the customer flow of the published world; the game season's Collection")
    print("options, physical stores, from the initial allocation's arrival to exit; money and online apart). If the same")
    print("run was measured under two names the second name points to the base (Ruling R30).")
    group = None
    for name, e in v.game["runs"].items():
        if e.get("group") != group:
            group = e.get("group")
            sub(f"group: {group}")
        if "same_as" in e:
            print(f"  {name} = {e['same_as']} (the same run)  [{arm_text(e)}]")
            continue
        if name not in v.valid:
            print(f"  {name}  [missing: not valid in the cache]")
            continue
        o = e["metrics"]
        print(f"  {name}  [{arm_text(e)}]")
        part = [f"{a}={fmt(a, o[a])}" for a in METRIC_ORDER if a in o] + [
            f"{a}={s(o[a], 2)}" for a in o if a not in FORMAT]
        for i in range(0, len(part), 6):
            print("    " + " · ".join(part[i:i + 6]))
        ek.append((f"{name}: sales ≤ demand", o["sales_units"] <= o["demand_units"]))
        if e.get("resolution", {}).get("arm") != "lumoda":
            ek.append((f"{name}: the engine did not clip the arm", o["clipped_units"] == 0))
        if e.get("resolution", {}).get("arm") not in ("lumoda", "uncertainty") \
                and e.get("resolution", {}).get("hold") == 0.0 and v.rule is not None:
            ek.append((f"{name}: at t = 0 initial allocation + what the cap left = U",
                       int(o["initial_allocation_units"] + o["cap_left_units"]) == v.rule["u_units"]))
    pk = share_arms(v)
    sub("share block (t = 0: everyone ships as much as Lumoda; reactive RPT and markdown)")
    arms = share_rows(v)
    if not oracle_measured(v):
        print("  oracle: could not be measured (the independence of the early demand did not hold)")
    _compare_table(v, arms)
    print("  goods flow (units): initial allocation, RPT, total goods (initial buy + RPT − quality rejects), the game")
    print("  options' replenishment, season-end leftover (stores / DC), online sales")
    _goods_table(v, arms)
    print("  online (sells from the same DC): " + " · ".join(
        f"{lb} {s(M(v, name)['online_sales'])} units, gross profit {try_(M(v, name)['gross_profit_try_online'])}"
        for lb, name in arms))
    for lb, name in arms[1:]:
        print(f"  {lb} − lumoda: {_diff_line(v, 'lumoda', name)}")
    sub("the share block's best (choice.json; Ruling R43: from the uncapped lookalike and forecast; measured on SS25, "
        "in-sample)")
    sc = v.choice or {}
    if sc:
        print(f"  rule: {sc.get('rule')} (threshold {s(sc.get('threshold_pts'), 1)} pts)")
        for a in sc.get("candidates", []):
            print(f"  candidate {a['name']}: availability {pct(a['availability'], 2)} · leftover "
                  f"{pct(a['season_end_leftover_pct'], 2)}")
        print(f"  best: {sc.get('name')} ({sc.get('arm')})")
    print("  note: markdown_try is the gross markdown amount, gross profit is net sales − cost of goods; the two are "
          "not added")

    lu, eq = M(v, "lumoda"), M(v, "share_equal")
    question(1, "Is Lumoda's plan share better than an equal allocation (the same goods, t = 0)? Lumoda / equal (the "
             f"direction of the plan share): availability {pct(lu['availability'], 1)} / {pct(eq['availability'], 1)} "
             f"({signed(diff1(eq['availability'], lu['availability']), 1)} pts, "
             f"{direction(lu['availability'], eq['availability'], True, 1)}) · season-end leftover "
             f"{pct(lu['season_end_leftover_pct'], 1)} / {pct(eq['season_end_leftover_pct'], 1)} "
             f"({direction(lu['season_end_leftover_pct'], eq['season_end_leftover_pct'], False, 1)}) · full-price STR "
             f"{pct(lu['full_price_str'], 1)} / {pct(eq['full_price_str'], 1)} "
             f"({direction(lu['full_price_str'], eq['full_price_str'], True, 1)}) · gross profit "
             f"{try_(lu['gross_profit_try'])} / {try_(eq['gross_profit_try'])} "
             f"({direction(lu['gross_profit_try'], eq['gross_profit_try'], True, 0)}) · share WAPE "
             f"{s(lu['share_wape'], 3)} / {s(eq['share_wape'], 3)} ({direction(lu['share_wape'], eq['share_wape'], False, 3)})")
    q2 = []
    oracle = oracle_measured(v)
    for lb, name in (("lookalike", pk["lookalike"]), ("forecast", pk["forecast"])):
        o = M(v, name)
        part = (f"{lb} {pct(o['availability'], 1)} ({signed(diff1(lu['availability'], o['availability']), 1)} pts), "
                f"WAPE {s(o['share_wape'], 3)}")
        if oracle:
            orc = M(v, "share_oracle")
            ka = closed_share(o["availability"], lu["availability"], orc["availability"], 2)
            kw = closed_share(o["share_wape"], lu["share_wape"], orc["share_wape"], 3)
            part += (f", closed of the gap between the oracle and Lumoda: availability {y(ka, 0) if ka is not None else '—'}, "
                     f"WAPE {y(kw, 0) if kw is not None else '—'}")
        q2.append(part)
    if oracle:
        orc = M(v, "share_oracle")
        oracle_m = (f"oracle {pct(orc['availability'], 1)} ({signed(diff1(lu['availability'], orc['availability']), 1)} "
                    f"pts), WAPE {s(orc['share_wape'], 3)}")
    else:
        oracle_m = "oracle could not be measured (the independence of the early demand did not hold)"
    question(2, f"How far do the lookalike and LightGBM beat the plan share, how much of the oracle's gap do they close? "
             f"Lumoda {pct(lu['availability'], 1)}, WAPE {s(lu['share_wape'], 3)} · " + " · ".join(q2)
             + f" · {oracle_m}. All ship the same goods (t = 0, uncapped); the capped arms are in CAP")


def paths_section(v, ek) -> None:
    pl = v.paths
    if not pl:
        raise Missing("paths.json")
    paths = pl["paths"]
    p_order = sorted(paths, key=int)
    arms = pl.get("arms", list(game.PATH_ARMS))
    missing = [f"path {p} {k}" for p in p_order for k in arms if (p, k) not in v.path_valid]
    if missing:
        raise Missing(*missing)
    print(f"{s(len(p_order))} demand paths: path 0 the published world, path p > 0 another customer flow in the same "
          f"world (demand seed {pl['base']} + p). Only the Poisson and substitution draws change; the product surprises "
          f"(λ) are fixed (spec §0/13):")
    print("robustness to sampling noise, not to different product successes. On every path the lookalike index and LightGBM")
    print("are learnt again from that path's Lumoda history, the oracle from that path's Lumoda hidden truth; the calibration is path 0's.")
    print("The arms ship the same goods (t = 0; lookalike and forecast uncapped, Ruling R44).")
    for p in p_order:
        g = paths[p].get("inputs", {})
        lo = paths[p]["runs"]["lumoda"]["metrics"]
        print(f"  path {p}: demand seed {paths[p]['demand_seed'] if paths[p]['demand_seed'] is not None else 'published'} · "
              f"demand of the Lumoda run (game cells) {s(lo['demand_units'])} units · learning rows "
              f"{s(g.get('learning_rows'))} · decision day {g.get('decision_day', '—')}")
    seed = [paths[p]["demand_seed"] for p in p_order]
    ek += [("paths: the demand seeds differ", len(set(map(str, seed))) == len(p_order)),
           ("paths: the demand of the Lumoda runs differs from path to path",
            len({paths[p]["runs"]["lumoda"]["metrics"]["demand_units"] for p in p_order}) == len(p_order)),
           ("paths: every path's learnt inputs from that path's Lumoda run (path 0 published)",
            all(paths[p].get("inputs", {}).get("source") == ("published" if int(p) == 0 else paths[p]["runs"]["lumoda"]["key"])
                for p in p_order)),
           ("paths: the lookalike index and LightGBM differ from path to path",
            len({paths[p].get("inputs", {}).get("index") for p in p_order}) == len(p_order)
            and len({paths[p].get("inputs", {}).get("forecaster") for p in p_order}) == len(p_order))]
    pi = v.path_independence or {}
    print("  the oracle's independence (p<p>_oracle ↔ p<p>_lumoda early primary demand): " + " · ".join(
        f"path {p} {'holds' if pi.get(p) else 'does not hold'}" for p in p_order if int(p) > 0))
    metrics = (("availability", 2), ("season_end_leftover_pct", 2), ("lost_sales_rate", 2), ("full_price_str", 2),
               ("share_wape", 3), ("gross_profit_try", 0), ("markdown_try", 0))
    value = {(k, m): [paths[p]["runs"][k]["metrics"][m] for p in p_order] for k in arms for m, _ in metrics}
    for m, n in metrics:
        sub(f"{m} (path {' · '.join(p_order)}; min / median / max from the printed values)")
        for k in arms:
            if k == "oracle" and not all(pi.get(p) for p in p_order if int(p) > 0):
                print(f"  {k:<10} could not be measured (the independence did not hold on a path)")
                continue
            yv = [shown(x, n) for x in value[(k, m)]]
            print(f"  {k:<10}" + " · ".join(s(x, n) for x in yv) +
                  f"  | min {s(min(yv), n)} · median {s(statistics.median(yv), n)} · max {s(max(yv), n)}")
    sub(f"ahead on how many paths (k/{s(len(p_order))}: higher availability, STR, gross profit; lower leftover, lost "
        "sales, WAPE, markdown is ahead; from the printed values)")
    pairs = [(a, c) for i, a in enumerate(arms) for c in arms[:i]]
    for a, c in pairs:
        if "oracle" in (a, c) and not all(pi.get(p) for p in p_order if int(p) > 0):
            continue
        part = []
        for m, n in metrics:
            if m not in HIGHER_IS_BETTER:
                continue
            f = path_diffs(value[(a, m)], value[(c, m)], n)
            ahead = f["positive"] if HIGHER_IS_BETTER[m] else f["negative"]
            part.append(f"{m} ahead on {ahead}/{f['n']} paths (median diff {signed(f['median'], n)})")
        print(f"  {a} − {c}: " + " · ".join(part))
    sub("availability difference, one decimal (the two-decimal differences and the median rounded: one quantity, "
        "one value)")
    for a, c in pairs:
        if "oracle" in (a, c) and not all(pi.get(p) for p in p_order if int(p) > 0):
            continue
        f = path_diffs(value[(a, "availability")], value[(c, "availability")], 2)
        print(f"  {a} − {c}: " + " · ".join(signed(one_decimal(x), 1) for x in f["diffs"])
              + f" | median {signed(one_decimal(f['median']), 1)} · {a} ahead {f['positive']}/{f['n']}, "
                f"behind {f['negative']}/{f['n']}")
    k0 = paths["0"]["runs"] if "0" in paths else {}
    for short, e in k0.items():
        ek.append((f"paths: path 0 {short} = game.json ({e.get('name')})",
                   e.get("name") in v.game["runs"] and e["key"] == v.game["runs"][e["name"]]["key"]))
    ek += [(f"paths: path {p} {k_} uncapped (R44)", paths[p]["runs"][k_].get("resolution", {}).get("cap") is False)
           for p in p_order for k_ in ("lookalike", "forecast")]
    ek += [("paths: all done", all(paths[p].get("done") for p in p_order)),
           ("paths: 5 paths", len(p_order) == constants.PATH_COUNT),
           ("paths: the record with today's code (paths.code_digest)", all(paths[p].get("code") == v.paths_code
                                                                           for p in p_order))]


CAP_METRICS = (("initial_allocation_units", "initial alloc.", 0), ("availability", "avail.", 2),
               ("availability_first4", "first 4 wk", 2), ("lost_sales_rate", "lost", 2),
               ("season_end_leftover_pct", "leftover", 2), ("full_price_str", "FP STR", 2),
               ("markdown_try", "markdown TRY", 0), ("gross_profit_try", "gr. profit TRY", 0), ("share_wape", "WAPE", 3),
               ("replenishment_units", "repl.", 0))


def decomposition(part: list[tuple[str, float]], extra_text: str = "") -> str:
    """"total +0.95 = way −0.18 + hold-back +1.13 (to one decimal +1.0 / −0.2 / +1.1)": the two-decimal
    decomposition (it adds up) and each part's one-decimal form, the two-decimal value rounded once
    (R53; to one decimal the total may not add up)."""
    (l0, x0), *rest = part
    body = f"{l0} {signed(x0, 2)} = " + " + ".join(f"{lb} {signed(x, 2)}" for lb, x in rest)
    return body + f" (to one decimal {' / '.join(signed(one_decimal(x), 1) for _, x in part)}{extra_text})"


def _row(label: str, o: dict, metrics) -> str:
    return f"  {label:<28}" + "".join(f"{(pct(o[m], n) if FORMAT[m][0] == 'y' else s(o[m], n)):>14}"
                                      for m, _, n in metrics)


def cap_section(v, ek) -> None:
    print("Coverage cap (lookalike and forecast only): a store gets at most the forecast early demand of the first 6 weeks")
    print("(packs rounded up, at least 1); if the cap binds the extra packs go to the other stores, if everyone is at the cap the rest stays in the DC.")
    print("The capped arm leaves part of U in the DC, so it is a hidden hold-back arm. Decomposition (Ruling R43): the matched run (matched_<arm>) is")
    print("the same arm uncapped, t = the share the capped run left in the DC; capped − matched = the cap's way of allocating (the same")
    print("total goods; which store it sends the goods to and in which option it holds more back: matched holds the same t in every option),")
    print("matched − uncapped t 0 = the effect of holding back in the DC. Differences from the printed values; the one-decimal form")
    print("is the two-decimal difference rounded once (Ruling R53).")
    mh = v.game.get("matched_hold") or {}
    q3 = []
    for arm in ("lookalike", "forecast"):
        a, e_, c = f"share_{arm}_uncapped", f"matched_{arm}", f"share_{arm}_capped"
        oa, oe, oc = M(v, a), M(v, e_), M(v, c)
        et = mh.get(e_)
        if et is None:
            raise Missing(f"game.json matched_hold.{e_}")
        sub(f"{arm}: uncapped t 0 · matched t {s(et['hold'], 3)} · capped")
        print(f"  matched t = 1 − what the capped arm shipped ÷ U = 1 − {s(et['shipped_units'])} ÷ {s(et['u_units'])} "
              f"= {s(et['raw'], 4)} (rounded to 0.001)")
        print(f"  {'run':<28}" + "".join(f"{h:>14}" for _, h, _ in CAP_METRICS))
        for lb, o in (("uncapped t 0", oa), (f"matched ({e_})", oe), ("capped", oc)):
            print(_row(lb, o, CAP_METRICS))
        for lb, x, z in (("capped − matched (way)", e_, c), ("matched − uncapped (hold-back)", a, e_),
                         ("capped − uncapped (total)", a, c)):
            print(f"  {lb}: " + " · ".join(f"{h} {signed(diff(M(v, x)[m], M(v, z)[m], n), n)}"
                                          for m, h, n in CAP_METRICS))
        print(f"  capped: stores at the cap {s(oc['cap_binding'])} (option × store), left in the DC "
              f"{s(oc['cap_left_units'])} units; the matched run's initial allocation differs from the capped one's by "
              f"{signed(diff(oc['initial_allocation_units'], oe['initial_allocation_units']))} units (the pack floor and "
              "the rounding of t)")
        ek += [(f"CAP: {e_}'s t from the log of the source capped run ({c})",
                et.get("source") == c and et.get("key") == R(v, c)["key"]
                and int(et["shipped_units"]) == int(oc["initial_allocation_units"])),
               (f"CAP: {e_}'s initial allocation within 0.5% of U of the capped one's (the same goods)",
                abs(oe["initial_allocation_units"] - oc["initial_allocation_units"]) <= 0.005 * et["u_units"]),
               (f"CAP: {e_}'s U is the uncapped arm's",
                int(et["u_units"]) == int(oa["initial_allocation_units"] + oa["cap_left_units"]))]
        q3.append(f"{arm} (left in the DC as a share of U {y(et['hold'], 1)}): " + "; ".join(
            f"{lb_m} " + decomposition([("total", diff(oa[m], oc[m], 2)), ("way", diff(oe[m], oc[m], 2)),
                                        ("hold-back", diff(oa[m], oe[m], 2))])
            for m, lb_m in (("availability", "availability"), ("season_end_leftover_pct", "leftover"))))
    sm = {r_["name"]: r_ for r_ in v.cal.get("simulation", [])}
    cal = []
    for arm in ("lookalike", "forecast"):
        a, c = sm.get(f"cal_{arm}_uncapped"), sm.get(f"cal_{arm}_capped")
        if a and c:
            cal.append(f"{arm} {signed(diff1(a['availability'], c['availability']), 1)}")
    question(3, "What does the coverage cap alone gain? Capped − uncapped, split by matched hold-back (SS25, path 0; "
             "pts): " + " · ".join(q3) + (f"; in the calibration season capped − uncapped availability "
                                          f"{', '.join(cal)} pts (not split)" if cal else ""))


FIXED_ARMS = (("lumoda", "lumoda_scheduled"), ("equal", "fixed_equal"), ("lookalike", "fixed_lookalike"),
              ("forecast", "fixed_forecast"), ("oracle", "fixed_oracle"))
FIXED_METRICS = (("availability", 2), ("season_end_leftover_pct", 2), ("full_price_str", 2), ("lost_sales_rate", 2),
                 ("markdown_try", 0), ("gross_profit_try", 0))


def fixed_schedule_section(v, ek) -> None:
    print("Fixed schedule: the lumoda run's RPT orders and markdown rates are replayed as they are on the game options;")
    print("the other options are Lumoda's. The arms' initial allocation is the same; RPT and markdown do not react to the allocation, the total goods are the same.")
    print("Decomposition (from the printed values): total difference = reactive arm − lumoda; direct = fixed arm − lumoda_scheduled;")
    print("reaction = total − direct (the part of the RPT and markdown reaction to the allocation). Lookalike and forecast uncapped (Ruling R46):")
    print("every arm ships the same goods; the reactive counterpart has the same arm and the same cap (`share_counterpart`).")
    lu, ls = M(v, "lumoda"), M(v, "lumoda_scheduled")
    same = all(abs(float(lu[a]) - float(ls[a])) < 1e-9 for a in lu)
    ek += [(f"FIXED SCHEDULE: {a} uncapped (R46)", R(v, a)["resolution"].get("cap") is False)
           for a in ("fixed_lookalike", "fixed_forecast")]
    print(f"  lumoda_scheduled = lumoda (every metric, the replay equivalence): {'yes' if same else 'no'}")
    ek.append(("FIXED SCHEDULE: lumoda_scheduled equals lumoda in every metric", same and set(lu) == set(ls)))
    rows = []
    for arm, fixed in FIXED_ARMS:
        reactive = share_counterpart(v, fixed)
        if arm == "oracle" and not (oracle_measured(v, "share_oracle") and oracle_measured(v, "fixed_oracle")):
            print("  oracle: could not be measured (the independence of the early demand did not hold)")
            continue
        rows.append((arm, fixed, reactive))
    _goods_table(v, [(f"{fx}", fx) for _, fx, _ in rows])
    _compare_table(v, [(f"{fx}", fx) for _, fx, _ in rows])
    q8 = []
    for arm, fixed, reactive in rows:
        of, orr = M(v, fixed), M(v, reactive)
        ek += [(f"FIXED SCHEDULE: {fixed} RPT units = lumoda's", int(of["rpt_units"]) == int(lu["rpt_units"])),
               (f"FIXED SCHEDULE: {fixed} total goods = lumoda's", int(of["total_goods"]) == int(lu["total_goods"]))]
        if arm == "lumoda":
            continue
        print(f"  {arm} ({reactive} ↔ {fixed}):")
        for m, n in FIXED_METRICS:
            tot = diff(lu[m], orr[m], n)
            dr = diff(ls[m], of[m], n)
            re = shown(tot - dr, n)
            share = ratio(dr, tot, n, n)
            print(f"    {m:<24} total {signed(tot, n)} = direct {signed(dr, n)} + reaction {signed(re, n)}"
                  f"{'' if share is None else f' (direct share {y(share, 0)})'}")
        tot = diff(lu["availability"], orr["availability"], 2)
        dr = diff(ls["availability"], of["availability"], 2)
        share = ratio(dr, tot, 2, 2)                     # the same calculation as the table's "direct share"
        q8.append(f"{arm}{' capped' if reactive.endswith('_capped') else ''} " + decomposition(
            [("total", tot), ("direct", dr), ("reaction", shown(tot - dr, 2))],
            "" if share is None else f"; direct share {y(share, 0)}"))
    question(8, "How much of the arms' difference comes from the allocation itself, how much from the reaction of RPT "
             "and markdown? Availability difference (pts, arm − Lumoda): " + " · ".join(q8))


def _hold_name(source: str, t: float, repl: str) -> str:
    return f"hold_{source}_t{round(t * 100):02d}{'_ros' if repl == 'ros' else ''}"


HOLD_METRICS = (("initial_allocation_units", "initial alloc.", 0), ("availability", "avail.", 2),
                ("availability_first4", "first 4 wk", 2), ("lost_sales_rate", "lost", 2),
                ("season_end_leftover_pct", "leftover", 2), ("full_price_str", "FP STR", 2),
                ("markdown_try", "markdown TRY", 0), ("replenishment_units", "repl.", 0), ("online_sales", "online", 0),
                ("gross_profit_try", "gr. profit TRY", 0))


def hold_section(v, ek) -> None:
    print("The hold rate t is relative to the shippable upper bound U (spec §0/9): the arm ships ⌊U × (1 − t)⌋ packs, the rest stays in the DC;")
    print("t = 0 is as much as Lumoda ships (Lumoda's 30% is relative to the initial buy, Ruling R27). Share source: Lumoda's plan")
    print(f"(lumoda_hold) and the share block's uncapped best ({choice_name(v)}; R43, chosen on SS25: an in-sample measurement).")
    print("Replenishment: Lumoda's rule (with the dead-stock gate) or ros (the in-stock-day rate of the last 14 days × 28 days, no gate; game cells only).")
    print("Online sells from the same DC: hold-back changes its online sales too (a column).")
    lu = M(v, "lumoda")
    sc = v.choice or {}
    for t in constants.HOLD_LEVELS:
        for repl in ("lumoda", "ros"):
            c = R(v, _hold_name("best", t, repl))["resolution"]
            ek.append((f"HOLD-BACK: {_hold_name('best', t, repl)}'s arm and cap are choice.json's best",
                       c.get("arm") == sc.get("arm") and c.get("cap") == sc.get("cap")))
    res = {}
    for source in ("lumoda", "best"):
        for repl in ("lumoda", "ros"):
            sub(f"share {source if source == 'lumoda' else 'the best'} · replenishment {repl}")
            print(f"  {'t':<6}" + "".join(f"{h:>14}" for _, h, _ in HOLD_METRICS))
            for t in constants.HOLD_LEVELS:
                o = M(v, _hold_name(source, t, repl))
                res[(source, repl, t)] = o
                print(f"  {pct(100 * t, 0):<6}" + "".join(
                    f"{(pct(o[m], n) if FORMAT[m][0] == 'y' else s(o[m], n)):>14}" for m, _, n in HOLD_METRICS))
            t0 = res[(source, repl, 0.0)]
            for t in constants.HOLD_LEVELS[1:]:
                o = res[(source, repl, t)]
                print(f"  t {pct(100 * t, 0)} − t 0%: availability {signed(diff(t0['availability'], o['availability'], 2), 2)} · "
                      f"leftover {signed(diff(t0['season_end_leftover_pct'], o['season_end_leftover_pct'], 2), 2)} · FP STR "
                      f"{signed(diff(t0['full_price_str'], o['full_price_str'], 2), 2)} · online "
                      f"{signed(diff(t0['online_sales'], o['online_sales']))} units · gross profit TRY "
                      f"{signed(diff(t0['gross_profit_try'], o['gross_profit_try']))}")
            for t in constants.HOLD_LEVELS:
                ek.append((f"HOLD-BACK: {_hold_name(source, t, repl)} does not exceed U",
                           v.rule is None or res[(source, repl, t)]["initial_allocation_units"] <= v.rule["u_units"]))
    sub("dependence on replenishment (ros − Lumoda, the same t and share; availability / leftover, pts)")
    for source in ("lumoda", "best"):
        print(f"  {source}: " + " · ".join(
            f"t {pct(100 * t, 0)} {signed(diff(res[(source, 'lumoda', t)]['availability'], res[(source, 'ros', t)]['availability'], 2), 2)} / "
            f"{signed(diff(res[(source, 'lumoda', t)]['season_end_leftover_pct'], res[(source, 'ros', t)]['season_end_leftover_pct'], 2), 2)}"
            for t in constants.HOLD_LEVELS))
    l0 = res[("lumoda", "lumoda", 0.0)]
    print(f"  hold_lumoda_t00 − lumoda (Lumoda fitted to U ↔ the engine's clipping; R28): availability "
          f"{signed(diff(lu['availability'], l0['availability'], 2), 2)} · leftover "
          f"{signed(diff(lu['season_end_leftover_pct'], l0['season_end_leftover_pct'], 2), 2)} · initial allocation "
          f"{signed(diff(lu['initial_allocation_units'], l0['initial_allocation_units']))} units")
    part = []
    for source in ("lumoda", "best"):
        for repl in ("lumoda", "ros"):
            dz = [(t, shown(res[(source, repl, t)]["availability"], 1)) for t in constants.HOLD_LEVELS]
            best_t = max(dz, key=lambda x: (x[1], -x[0]))[0]
            t0, t30 = res[(source, repl, 0.0)], res[(source, repl, 0.30)]
            part.append(f"{'Lumoda share' if source == 'lumoda' else 'best share'} × {repl}: t 0% → 30% "
                        f"{signed(diff1(t0['availability'], t30['availability']), 1)} pts availability, "
                        f"{signed(diff1(t0['season_end_leftover_pct'], t30['season_end_leftover_pct']), 1)} pts leftover; "
                        f"the highest availability at t {pct(100 * best_t, 0)}")
    question(4, "What is holding back in the DC worth, and does it depend on replenishment (Lumoda ↔ ros)? "
             + " · ".join(part))


def strategy_section(v, ek) -> None:
    a, c = "hold_best_t30", "uncertainty"
    info = v.uncertainty_t
    print(f"Hold-back by uncertainty (strategy proposal): the share from the uncapped best arm ({choice_name(v)}; R43); t")
    print("per option, an uncertain option holds more in the DC. Its counterpart is the same arm with a fixed t = 30% (hold_best_t30). Both are measured on SS25: in-sample.")
    print(f"t_o = clip(t̄ · (u_o / ū)^γ, 0, 2t̄), its mean weighted by initial buy t̄ = {pct(100 * v.cal.get('tbar', 0.3), 0)}; "
          f"measure {v.cal['uncertainty_measure']} (Spearman in the calibration {s(v.cal.get('uncertainty_spearman'), 3)}).")
    if info:
        print(f"  γ in the game {s(v.game.get('uncertainty_gamma'), 1)} · t in the run's decisions (the uncertainty log, "
              f"{s(info['option'])} options): {s(info['t_min'], 2)}–{s(info['t_max'], 2)} · mean weighted by initial "
              f"buy {s(info['t_mean'], 3)}")
        ek.append(("STRATEGY: the mean of the logged t_o weighted by initial buy is t̄",
                   abs(info["t_mean"] - v.cal.get("tbar", 0.3)) < 1e-6))
        old = (v.game.get("inputs") or {}).get("uncertainty")
        if old:
            ek.append(("STRATEGY: the logged t range equals the game.json input",
                       abs(old["t_min"] - info["t_min"]) < 1e-9 and abs(old["t_max"] - info["t_max"]) < 1e-9))
        print(f"  note: γ was chosen in the calibration season with a {v.cal.get('uncertainty_base')} "
              f"{'capped' if v.cal.get('cap') else 'uncapped'} base; in the game the base is uncapped (R43). The "
              f"availability difference between the γs was {s(v.cal.get('gamma_availability_range_pts'), 2)} pts there: "
              "the choice was taken as portable to this base, not tested again")
    else:
        raise Missing("uncertainty (decision log)")
    _compare_table(v, [("fixed t 30%", a), ("uncertainty", c)])
    _goods_table(v, [("fixed t 30%", a), ("uncertainty", c)])
    oa, oc = M(v, a), M(v, c)
    print(f"  uncertainty − fixed: {_diff_line(v, a, c)}")
    question(5, f"Does holding back by uncertainty beat a fixed hold-back with the same goods? Initial allocation "
             f"{s(oc['initial_allocation_units'])} / {s(oa['initial_allocation_units'])} units; availability "
             f"{pct(oc['availability'], 2)} / {pct(oa['availability'], 2)} "
             f"({signed(diff(oa['availability'], oc['availability'], 2), 2)} pts, "
             f"{direction(oc['availability'], oa['availability'], True, 2)}) · leftover "
             f"{pct(oc['season_end_leftover_pct'], 2)} / {pct(oa['season_end_leftover_pct'], 2)} "
             f"({direction(oc['season_end_leftover_pct'], oa['season_end_leftover_pct'], False, 2)}) · FP STR "
             f"{pct(oc['full_price_str'], 2)} / {pct(oa['full_price_str'], 2)} "
             f"({direction(oc['full_price_str'], oa['full_price_str'], True, 2)}); {signal_text(v.cal)}")


def signal_text(cal: dict) -> str:
    """The uncertainty measure's signal, by calibration.json's own threshold: if the γs' availability
    range is below `gamma_threshold_pts` the steepness of the curve did not change the result (weak);
    the Spearman is printed beside it."""
    rng, thr, rho = (cal.get("gamma_availability_range_pts"), cal.get("gamma_threshold_pts"),
                     cal.get("uncertainty_spearman"))
    if rng is None or thr is None:
        return f"Spearman {s(rho, 3)}"
    weak = shown(rng, 2) < shown(thr, 1)
    return (f"in the calibration the γs' availability range {s(rng, 2)} pts {'<' if weak else '≥'} threshold "
            f"{s(thr, 1)}: {'the signal of the measure is weak' if weak else 'the steepness of the curve changed the result'} "
            f"(Spearman {s(rho, 3)})")


def holds_back(e: dict) -> bool:
    """Does the run leave part of U in the DC (from its resolution): t > 0, t per option (uncertainty) or
    capped."""
    c = e.get("resolution", {})
    return c.get("hold") is None or bool(c.get("hold")) or bool(c.get("cap"))


def accuracy_section(v, ek) -> None:
    pk = share_arms(v)
    print("Allocation accuracy: the WAPE between the store share per option (initial allocation units) and the share of the run's true primary demand")
    print("in the early window, weighted by initial buy. Sitting: in 28 days < 20% of the initial units sold; fast sell-out: in 14 days ≥ 80%.")
    ind = v.independence or {}
    base = ind.get("_base")
    if base:
        print(f"  early window (lumoda): {s(base[0])} cell-days with demand, Σ primary demand {s(base[1])}; "
              f"independence: " + ", ".join(
                  f"{a} {'holds' if ok else 'does not hold' if ok is False else 'could not be opened'}"
                  for a, ok in sorted(ind.items(), key=lambda x: ordering.run_key(x[0])) if a != "_base"))
    arms = share_rows(v)
    if not oracle_measured(v):
        print("  oracle: could not be measured (the independence of the early demand did not hold)")
    print(f"  {'arm':<20}{'WAPE':>8}{'init. cells':>12}{'sitting':>9}{'sitting %':>10}{'fast':>8}{'fast %':>9}"
          f"{'at cap':>9}")
    for lb, name in arms:
        o = M(v, name)
        print(f"  {lb:<20}{s(o['share_wape'], 3):>8}{s(o['initial_cells']):>12}{s(o['sitting_cells']):>9}"
              f"{y(ratio(o['sitting_cells'], o['initial_cells'])):>10}{s(o['fast_sellout_cells']):>8}"
              f"{y(ratio(o['fast_sellout_cells'], o['initial_cells'])):>9}{s(o['cap_binding']):>9}")
    t = pd.DataFrame(v.cal["offline"])
    ch = t[t["chosen"].astype(bool) & t["stage"].isin(["lookalike", "forecast"])].set_index("stage")["wape"]
    tb = t[t["stage"] == "base"].set_index("candidate")["wape"]
    print(f"  in the calibration season (without runs, the same WAPE definition): lumoda {s(tb.get('lumoda'), 3)} · "
          f"equal {s(tb.get('equal'), 3)} · lookalike {s(ch.get('lookalike'), 3)} · forecast {s(ch.get('forecast'), 3)}")
    lu = M(v, "lumoda")
    print("  in the game season WAPE − lumoda: " + " · ".join(
        f"{lb} {signed(diff(lu['share_wape'], M(v, name)['share_wape'], 3), 3)}" for lb, name in arms[1:]))
    print(f"  the main arms that ship the same goods (R43): {pk['lookalike']}, {pk['forecast']}; the capped ones split in CAP")
    bd = v.lookalike_level
    if bd is None:
        raise Missing("share_lookalike_uncapped (level log)")
    hy = v.cal["hierarchy"]
    total = sum(bd.values())
    print(f"  the hierarchy level the lookalike arm used per option (the share_lookalike_uncapped log, minimum sample "
          f"{s(v.cal['min_count'])}): "
          + " · ".join(f"{' × '.join(d) if d else 'overall (the whole Collection)'} {s(bd.get(i, 0))}"
                       for i, d in enumerate(hy))
          + f" (total {s(total)} options)")
    ek.append(("ACCURACY: the lookalike level spread covers every game option", v.rule is None or total == v.rule["option"]))


def sizes_section(v, ek) -> None:
    print("Size mismatch (one pack 1-2-2-1-1, spec §0/5): broken pair = in an in-stock (store, option, day) pair one of the core")
    print("sizes (2–4) empty; size loss share = the part of the unmet demand on days when its size was empty while another size")
    print("of the same pair was in stock. Size-driven lost sales rate = lost sales rate × size loss share (pts, of demand).")
    arms = share_rows(v)
    print(f"  {'arm':<20}{'broken %':>10}{'size loss share':>17}{'lost':>8}{'size-driven':>13}{'sold-out cells':>16}")
    bk = {}
    for lb, name in arms:
        o = M(v, name)
        bk[lb] = shown(o["lost_sales_rate"], 2) * shown(o["size_loss_share"], 1) / 100
        print(f"  {lb:<20}{pct(o['broken_pair_share_pct'], 1):>10}{pct(o['size_loss_share'], 1):>17}"
              f"{pct(o['lost_sales_rate'], 2):>8}{s(bk[lb], 2):>13}{pct(o['sold_out_cell_pct'], 1):>16}")
    pool = [a for a, e in v.game["runs"].items() if "same_as" not in e and e.get("group") in ("equivalence", "share",
                                                                                              "matched", "hold",
                                                                                              "strategy")]
    if any(a not in v.valid for a in pool):
        raise Missing(*[a for a in pool if a not in v.valid])
    pool = [a for a in pool if a != "share_oracle" or oracle_measured(v)]
    val = {a: M(v, a)["size_loss_share"] for a in pool}
    holding = [a for a in pool if holds_back(R(v, a))]
    sending = [a for a in pool if a not in holding]
    sub("size loss share: runs that ship everything ↔ runs that hold back in the DC (t > 0, t per option or capped; "
        "from the resolution)")
    for lb, grp in (("ship everything", sending), ("hold back in the DC", holding)):
        print(f"  {lb} ({s(len(grp))} runs): " + " · ".join(f"{a} {pct(val[a], 1)}" for a in grp))
    # ties break by run name, in the Turkish order (`ordering.run_key`)
    lowest = min(pool, key=lambda a: (shown(val[a], 1), ordering.run_key(a)))
    highest = max(pool, key=lambda a: (shown(val[a], 1), ordering.run_key(a)))
    label = lambda a: "holds back in the DC" if a in holding else "ships everything"  # noqa: E731
    span = lambda g: f"{pct(min(val[a] for a in g), 1)}–{pct(max(val[a] for a in g), 1)}" if g else "—"  # noqa: E731
    question(6, f"How much of the lost sales is size mismatch, and which arm cannot reduce it? Size loss share Lumoda "
             f"{pct(val['lumoda'], 1)} (size-driven lost sales {s(bk['lumoda'], 2)} pts); lowest {lowest} "
             f"{pct(val[lowest], 1)} ({label(lowest)}), highest {highest} {pct(val[highest], 1)} ({label(highest)}); "
             f"{s(len(sending))} runs that ship everything {span(sending)}, {s(len(holding))} runs that hold back in "
             f"the DC {span(holding)}")
    sub("what stays in the DC size by size (five-size options; size order 1 → 5)")
    for lb, name in arms[:1] + [("best, t 30% (hold_best_t30)", "hold_best_t30")]:
        o = M(v, name)
        print(f"  {lb}: not shipped against the initial buy " + " / ".join(pct(o[f"left_from_buy_size_{i}"], 1)
                                                                          for i in range(1, 6))
              + " · actually left in the DC " + " / ".join(pct(o[f"left_in_dc_size_{i}"], 1) for i in range(1, 6)))
        print(f"    the first size to sell out (among the cells with a sold-out size; share of cells with at least one "
              f"size sold out {pct(o['sold_out_cell_pct'], 1)}): "
              + " / ".join(pct(o[f"first_sold_out_size_{i}"], 1) for i in range(1, 6)))
    lu = M(v, "lumoda")
    total = (v.published or {}).get("size_units")
    buy = " / ".join(y(ratio(a, int(total["units"].sum()))) for a in total["units"]) if total is not None else "—"
    first_out = max(range(1, 6), key=lambda i: shown(lu[f"first_sold_out_size_{i}"], 1))
    question(7, "What does \"30% in the DC\" mean size by size? In Lumoda not shipped against the initial buy (size "
             "1 → 5): " + " / ".join(pct(lu[f"left_from_buy_size_{i}"], 1) for i in range(1, 6))
             + f" (the size shares of the initial buy {buy}; the pack gives the smallest size {y(1 / 7)}); in the season "
             f"the size that sells out first is most often size {s(first_out)} "
             f"({pct(lu[f'first_sold_out_size_{first_out}'], 1)})")


def story_section(v, ek) -> None:
    st = v.story
    if not st:
        raise Missing("story.json")
    if v.cells is None or v.plan is None:
        raise Missing("lumoda (cells)")
    a = st["detail"]
    sc = st["scene"]
    print(f"Scene (the published world, Lumoda's initial allocation; the ladder Ruling R36): {a['option_id']} "
          f"{a['name']} ({a['category']}); step {s(st['step'])} ({', '.join(sc['relaxed']) or 'nothing relaxed'}); "
          f"arm {st['arm']['name']}")
    h = v.cells
    hs = h[h["option_id"] == a["option_id"]].set_index("store_id")
    t, bt = hs.loc[a["overflow_store_id"]], hs.loc[a["sellout_store_id"]]
    p = v.plan
    pk = p[p["category"] == a["category"]]
    plan_total = float(pk["sales_target"].sum())
    ph = pk.set_index("store_id")["sales_target"]
    print(f"  the option's Lumoda initial allocation {s(a['total'])} units, {s(a['store_count'])} physical stores; "
          f"arrival {pd.Timestamp(t['arrival']).date()} (overflowing) / {pd.Timestamp(bt['arrival']).date()} (sold out)")
    print(f"  overflowing {a['overflow_store']} ({a['overflow_store_id']}): {s(a['overflow_initial_units'])} units (its "
          f"share of the option {y(a['overflow_share'])}, the largest share) · in 28 days {s(a['overflow_sales_28'])} sales "
          f"({y(ratio(a['overflow_sales_28'], a['overflow_initial_units']))}) · in 14 days {s(t['sales_14'])} · "
          f"sitting {s(a['sitting'])} units")
    print(f"    plan: {constants.GAME_SEASON} {a['category']} sales target {s(ph.get(a['overflow_store_id']))} units, rank "
          f"among the physical stores {s(a['overflow_plan_rank'])} / {s(len(pk))}; its share of the category's plan "
          f"{y(ratio(ph.get(a['overflow_store_id']), plan_total))}")
    print(f"  sold out {a['sellout_store']} ({a['sellout_store_id']}): {s(a['sellout_initial_units'])} units (its share "
          f"of the option {y(a['sellout_share'])}) · in 14 days {s(a['sellout_sales_14'])} sales "
          f"({y(a['sellout_ratio'])}) · in 28 days {s(bt['sales_28'])} (with replenishment)")
    print(f"    plan: sales target {s(ph.get(a['sellout_store_id']))} units, rank {s(bt['plan_rank'])} / {s(len(pk))}; "
          f"its share of the category's plan {y(ratio(ph.get(a['sellout_store_id']), plan_total))}")
    print(f"  arm ({st['arm']['name']}, with pre-decision information only): to the overflowing store "
          f"{s(a['arm_overflow_units'])} units (as a share of Lumoda's units "
          f"{y(ratio(a['arm_overflow_units'], a['overflow_initial_units']))}), to the sold-out store "
          f"{s(a['arm_sellout_units'])} units ({s(ratio(a['arm_sellout_units'], a['sellout_initial_units']), 1)} times "
          f"Lumoda's units)")
    alt = st.get("alternative_scene")
    if alt:
        print(f"  alternative: {alt['option_id']} {alt['name']} (step {s(alt['step'])}; "
              f"{', '.join(alt['relaxed']) or 'nothing relaxed'}): overflowing {alt['overflow_store']} "
              f"{s(alt['overflow_initial_units'])} units, in 28 days {s(alt['overflow_sales_28'])} "
              f"({y(ratio(alt['overflow_sales_28'], alt['overflow_initial_units']))}), plan rank "
              f"{s(alt['overflow_plan_rank'])}, arm {s(alt['arm_overflow_units'])} · sold out {alt['sellout_store']} "
              f"{s(alt['sellout_initial_units'])} units, in 14 days {s(alt['sellout_sales_14'])}, arm "
              f"{s(alt['arm_sellout_units'])}")
    print("  the ladder's candidate counts (step 0 → 4): " + " · ".join(s(x) for x in st["candidate_counts"]))
    lum = v.game["runs"].get("lumoda", {})
    arm = v.game["runs"].get(st["arm"]["name"], {})
    sl, sa = st["source"]["lumoda"], st["source"]["arm"]
    ek += [("STORY: the source lumoda run is game.json's", sl.get("key") == lum.get("key")
            and sl.get("folder") == f"lumoda_{lum.get('key', '')[:20]}"),
           ("STORY: the source arm run is game.json's", sa.get("name") == st["arm"]["name"] and sa.get("key") == arm.get("key")
            and sa.get("folder") == f"{arm.get('same_as') or st['arm']['name']}_{arm.get('key', '')[:20]}"),
           ("STORY: the arm is choice.json's best", (v.choice or {}).get("name") == st["arm"]["name"]),
           ("STORY: the overflowing store's units and sales = the cell table",
            int(t["units"]) == a["overflow_initial_units"] and int(t["sales_28"]) == a["overflow_sales_28"]),
           ("STORY: the sold-out store's units and sales = the cell table",
            int(bt["units"]) == a["sellout_initial_units"] and int(bt["sales_14"]) == a["sellout_sales_14"]),
           ("STORY: the option total and store count = the cell table",
            int(hs["units"].sum()) == a["total"] and len(hs) == a["store_count"]),
           ("STORY: the overflowing store's plan rank = the plan table", int(t["plan_rank"]) == a["overflow_plan_rank"])]


def demo_section(v, ek) -> None:
    import scenarios

    if not v.demo:
        raise Missing("demo (scenarios.build)")
    print("Dial: share source × the share held back in the DC (relative to U) = 12 combinations; path 0, from the cache")
    print("only. The values with the same rounding as the file on the site (percentages one decimal, units whole).")
    res = v.demo["results"]
    measures = list(scenarios.SUMMARY_METRICS)
    print(f"  {'combination':<14}" + "".join(f"{o:>24}" for o in measures))
    for key, g in res.items():
        print(f"  {key:<14}" + "".join(f"{s(g['summary'][o], scenarios.SUMMARY_METRICS[o][1]):>24}" for o in measures))
    sub("the dial's differences (from the printed values)")
    for share in scenarios.SHARES:
        k = lambda t, m: res[scenarios.key(share, t)]["summary"][m]  # noqa: E731
        print(f"  {share:<10} hold-back 0% → 15% → 30%: availability "
              f"{signed(diff(k(0, 'availability'), k(15, 'availability'), 1), 1)}"
              f" / {signed(diff(k(15, 'availability'), k(30, 'availability'), 1), 1)} · leftover "
              f"{signed(diff(k(0, 'end_of_season_left_pct'), k(15, 'end_of_season_left_pct'), 1), 1)} / "
              f"{signed(diff(k(15, 'end_of_season_left_pct'), k(30, 'end_of_season_left_pct'), 1), 1)}")
    for t in scenarios.HOLDS:
        lu = res[scenarios.key("lumoda", t)]["summary"]
        print(f"  hold-back {t}%: arm − Lumoda availability " + " · ".join(
            f"{p} {signed(diff(lu['availability'], res[scenarios.key(p, t)]['summary']['availability'], 1), 1)}"
            for p in scenarios.SHARES[1:]))
    sub("arm − Lumoda availability from the dial's runs, two decimals (the dial shows its levels with one decimal; "
        "the differences above are the differences of those printed levels)")
    avail = lambda p, t: M(v, v.game["runs"][(name := scenarios.run_name(v.game, p, t))].get("same_as", name))["availability"]  # noqa: E731
    for t in scenarios.HOLDS:
        print(f"  hold-back {t}%: " + " · ".join(f"{p} {signed(diff(avail('lumoda', t), avail(p, t), 2), 2)}"
                                                for p in scenarios.SHARES[1:]))
    file = v.demo_file or {}
    ek += [("DEMO: 12 combinations", len(res) == 12),
           ("DEMO: the file on the site = the report's combinations",
            file.get("results") == res and file.get("parameters") == v.demo["parameters"])]


CLUSTER_ARMS = (("cluster: sales volume grade (K2)", "cluster_k2"), ("cluster: region (K1)", "cluster_k1"),
                ("cluster: region × sales volume grid (K3)", "cluster_k3"), ("cluster: ML recommendation", "cluster_ml"),
                ("cluster: hidden segment", "cluster_hidden"))
PATH0_ONLY_CLUSTERS = ("cluster_k2", "cluster_k1")         # not run on the paths (k3 on the paths too, Ruling R23)
CLUSTER_COMPARISON = (("lumoda", "lumoda"), ("equal", "share_equal"), ("lookalike (store history)", "share_lookalike_uncapped"),
                      ("forecast (LightGBM)", "share_forecast_uncapped"), ("oracle", "share_oracle"))
CLUSTER_PATH_ARMS = ("lumoda", "lookalike", "forecast", "cluster_k3", "cluster_ml", "cluster_hidden")
CLUSTER_PATH_PAIRS = (("cluster_ml", "lumoda"), ("cluster_ml", "lookalike"), ("cluster_ml", "forecast"),
                      ("cluster_hidden", "cluster_ml"), ("cluster_ml", "cluster_k3"), ("cluster_k3", "lumoda"))


def direction1(a, b, higher_is_better: bool = True) -> str:
    """a's direction against b, from the printed one-decimal difference (`diff1(b, a)`): "ahead" | "behind" |
    "level"."""
    d = diff1(b, a)
    if d == 0:
        return "level"
    return "ahead" if (d > 0) == higher_is_better else "behind"


def path_direction(f: dict) -> str:
    """The direction of a − b over the paths, from the two-decimal differences printed per path (`path_diffs`;
    higher is better): ahead on all / behind on all / ahead on k/n paths, behind on j/n (level ones apart)."""
    n, ahead, behind = f["n"], f["positive"], f["negative"]
    if n and ahead == n:
        return f"ahead on all {n} paths"
    if n and behind == n:
        return f"behind on all {n} paths"
    level = n - ahead - behind
    return f"ahead on {ahead}/{n} paths, behind on {behind}/{n}" + (f", level on {level}/{n}" if level else "")


def effective_level(level_full: dict) -> int | None:
    """If every option of the choice is on one level, that level (a HIERARCHY index): the share is the same as
    with the choice whose hierarchy starts at that level (the "finer level first" tie-break may show the first
    level finer); otherwise None."""
    d = [int(i) for i, n in level_full.items() if n]
    return d[0] if len(d) == 1 else None


def _level_text(level_full: dict, hierarchy) -> str:
    """`level_full` (HIERARCHY index → number of options) in readable form."""
    return " · ".join(f"{' × '.join(hierarchy[int(i)]) or 'overall'} {s(n)}"
                      for i, n in sorted(level_full.items(), key=lambda x: int(x[0])) if n)


def _by_store(d: dict) -> list:
    """The items of a store id → value dict in canonical store order (the Turkish `sorted`)."""
    return [(m, d[m]) for m in ordering.sort_values(d, "store_id")]


def cluster_section(v, ek) -> None:
    """The Store Clustering case's QUESTION 7 (spec 2026-10-20 §4.4): the cluster share arms, calibration,
    path 0, the paths."""
    print("The Store Clustering case's question: what does a plan by cluster give in the Initial Allocation? The cluster share")
    print("(store_clustering.cluster_share) is the lookalike index at cluster level: in a past option the cluster's relative")
    print("rate, the mean of its member stores' relative rates; share = the cluster's relative rate at the new option's similarity")
    print("level × the store's scale (its past Collection demand against the cluster mean; a store without a history takes its cluster's median scale).")
    print("The arms are run with OracleArm (arm name oracle in the log, Ruling R2); t = 0, uncapped: the same goods as Lumoda (⌊U⌋). The hidden segment")
    print("arm is measurement only (it does not exist in real life): the best structure clustering can reach. A new store is assigned in the ML arm")
    print("by 5-NN on its static features, and carries its true segment in the hidden arm.")
    kk = v.cluster_cal
    if not kk:
        raise Missing(f"output/{game.CLUSTER_CALIBRATION_FILE}")
    hy = kk["hierarchy"]
    sub(f"calibration ({kk['season']}, without runs; decision day {kk['decision_day']}, learning "
        f"{', '.join(kk.get('closed_seasons', []))}; the clusters rebuilt on that day)")
    print(f"  grid: the hierarchy's first level × minimum sample threshold "
          f"{', '.join(s(e) for e in kk['grid']['min_count'])}; measure the share WAPE (CALIBRATION's definition, "
          "weighted by initial buy); rule: " + kk["rule"])
    print("  first level (the hierarchy goes down from that level to overall): " + " · ".join(
        f"{b} {' × '.join(hy[b]) or 'overall only'}" for b in kk["grid"]["start"]))
    for st, b in kk["clusters"].items():
        if st.startswith("_"):
            continue
        print(f"  {st:<6} {s(b['group'])} groups, sizes {' / '.join(s(n) for n in b['sizes'])} ({s(b['stores'])} stores)"
              + (f"; {b['family']} {b['method']} k = {s(b['k'])}" if st == "ml" else ""))
    t = pd.DataFrame(kk["table"])
    for st, ch in kk["choice"].items():
        ts = t[t["structure"] == st]
        print(f"  {st}: WAPE (rows the first level, columns minimum sample "
              f"{' / '.join(s(e) for e in kk['grid']['min_count'])})")
        for start in kk["grid"]["start"]:
            r = ts[ts["start"] == start].set_index("min_count")["wape"]
            print(f"    {start}  " + "  ".join(f"{s(r.get(e), 3):>6}" for e in kk["grid"]["min_count"]))
        dt = ts[(ts["start"] == ch["start"]) & (ts["min_count"] == ch["min_count"])]["level_full"].iloc[0]
        el = effective_level(dt)
        same = (f"; in the grid the row first level {ch['start']}, minimum sample {s(ch['min_count'])} (the share the "
                f"same as with first level {el})"
                if el is not None and el != int(ch["start"]) else
                f"; in the grid the row first level {ch['start']}, minimum sample {s(ch['min_count'])}")
        print(f"    chosen (effective level): {_level_text(dt, hy)}; WAPE {s(ch['wape'], 3)}{same}; "
              f"at the grid's edge: {'yes' if ch['at_grid_edge'] else 'no'}")
    tk = pd.DataFrame(v.cal["offline"])
    chosen = tk[tk["chosen"].astype(bool) & tk["stage"].isin(["lookalike", "forecast"])].set_index("stage")["wape"]
    base = tk[tk["stage"] == "base"].set_index("candidate")["wape"]
    print(f"  the other shares in the same season (CALIBRATION): lumoda {s(base.get('lumoda'), 3)} · equal "
          f"{s(base.get('equal'), 3)} · lookalike {s(chosen.get('lookalike'), 3)} · forecast {s(chosen.get('forecast'), 3)}")

    sub("clusters (the game season's decision day; path 0)")
    ag = v.cluster_agreement
    if ag:
        print(f"  agreement with the hidden segment (measurement only; {s(ag['candidate'])} candidates, "
              f"{s(ag['clustered'])} clustered): " + " · ".join(
                  f"{st} ARI {s(r['ari'], 3)} (among the clustered {s(r['ari_clustered'], 3)})"
                  for st, r in ag["structure"].items() if st != "hidden"))
        print("  stores diverging from their ML cluster's majority segment: " + (", ".join(
            f"{a['store_id']}{' (new)' if a['new'] else ''} ML cluster {a['ml']} ({a['ml_majority']}), truly {a['hidden']}"
            for a in ag["diverging"]) or "none"))
    gk = v.game.get("inputs", {}).get("cluster", {})
    missing = [name for _, name in CLUSTER_ARMS if name.removeprefix("cluster_") not in gk]
    if missing:
        raise Missing(*(f"game.json inputs.cluster ({name})" for name in missing))
    for lb, name in CLUSTER_ARMS:
        b = gk[name.removeprefix("cluster_")]
        km = b["clustering"]
        print(f"  {name:<15} {km['source']}, {s(km['group'])} groups ({' / '.join(s(n) for n in km['sizes'])}), identity "
              f"{km['identity'][:12]}"
              + (f"; {km['family']} {km['method']} k = {s(km['k'])}, recommendation identity "
                 f"{km['recommendation_identity'][:12]}, new store assignment "
                 + ", ".join(f"{m} → cluster {c}" for m, c in _by_store(km["new_assignment"])) if name == "cluster_ml" else ""))
        print(f"    levels (game options): {_level_text(b['level_full'], hy)} · median scale taken by: "
              + (", ".join(f"{m} {s(x, 3)}" for m, x in _by_store(b["median_scaled"])) or "none")
              + f" · candidates without a cluster (in the approximate candidate set): "
                f"{', '.join(b['unlabelled_candidates']) or 'none'}")

    sub("path 0 (game season; the same goods, t = 0, reactive RPT and markdown)")
    comp = [(lb, name) for lb, name in CLUSTER_COMPARISON if name != "share_oracle" or oracle_measured(v)]
    rows = comp + list(CLUSTER_ARMS)
    width = max(26, max(len(lb) for lb, _ in rows) + 1)     # the longest label fits (rows aligned)
    _compare_table(v, rows, width=width)
    _goods_table(v, rows, width=width)
    kd = v.cluster_check or {}
    for _, name in CLUSTER_ARMS:
        d = kd.get(name)
        if d is not None:
            print(f"  {name}: {s(d['candidate'])} candidates in the decisions (option, store; {s(d['candidate_stores'])} "
                  f"stores), in the dictionary {s(d['candidates_in_dict'])}, share > 0 {s(d['candidate_positive'])}; "
                  f"dictionary {s(d['dict_pairs'])} pairs")
    for lb, name in CLUSTER_ARMS:
        print(f"  {name} − lookalike: {_diff_line(v, 'share_lookalike_uncapped', name)}")
        print(f"  {name} − forecast: {_diff_line(v, 'share_forecast_uncapped', name)}")
    print(f"  cluster_hidden − cluster_ml: {_diff_line(v, 'cluster_ml', 'cluster_hidden')}")
    print(f"  cluster_k2 − lumoda (plan by sales volume grade ↔ Lumoda's store plan): {_diff_line(v, 'lumoda', 'cluster_k2')}")
    print(f"  cluster_k3 − lumoda (plan by Lumoda's groups ↔ Lumoda's store plan): {_diff_line(v, 'lumoda', 'cluster_k3')}")
    print(f"  cluster_ml − cluster_k3 (ML cluster ↔ Lumoda's groups): {_diff_line(v, 'cluster_k3', 'cluster_ml')}")
    print("  availability difference, one decimal (the two-decimal difference rounded once): " + " · ".join(
        f"{a} − {c} {signed(diff1(M(v, c)['availability'], M(v, a)['availability']), 1)}"
        for a, c in (("cluster_ml", "share_lookalike_uncapped"), ("cluster_ml", "share_forecast_uncapped"),
                     ("cluster_k2", "lumoda"), ("cluster_k1", "lumoda"), ("cluster_k3", "lumoda"),
                     ("cluster_ml", "lumoda"), ("cluster_ml", "cluster_k3"), ("cluster_hidden", "cluster_ml"))))

    pl = (v.paths or {}).get("paths", {})
    p_order = sorted(pl, key=int)
    sub(f"paths ({s(len(p_order))} demand paths; on path p > 0 the clusters and the learning are rebuilt from that "
        "path's Lumoda tables)")
    missing = [f"path {p} {k}" for p in p_order for k in CLUSTER_PATH_ARMS if (p, k) not in v.path_valid]
    if missing or not p_order:
        raise Missing(*(missing or ["paths.json"]))
    for p in p_order:
        km = pl[p]["runs"]["cluster_ml"]["cluster"]["clustering"]
        print(f"  path {p}: ML {km['source']}, {km.get('family')} {km.get('method')} k = {s(km.get('k'))} "
              f"({' / '.join(s(n) for n in km['sizes'])}), new store assignment "
              + (", ".join(f"{m} → {c}" for m, c in _by_store(km.get("new_assignment") or {})) or "none"))
        k3 = pl[p]["runs"]["cluster_k3"]["cluster"]["clustering"]
        print(f"    K3 (Lumoda's groups): {k3['source']}, {s(k3['group'])} groups ({' / '.join(s(n) for n in k3['sizes'])}), "
              f"identity {k3['identity'][:12]}")
    value = {(k, o): [pl[p]["runs"][k]["metrics"][o] for p in p_order] for k in CLUSTER_PATH_ARMS
             for o in ("availability", "season_end_leftover_pct", "share_wape")}
    for o, n in (("availability", 2), ("season_end_leftover_pct", 2), ("share_wape", 3)):
        print(f"  {o}:")
        for k in CLUSTER_PATH_ARMS:
            yv = [shown(x, n) for x in value[(k, o)]]
            print(f"    {k:<15}" + " · ".join(s(x, n) for x in yv)
                  + f"  | min {s(min(yv), n)} · median {s(statistics.median(yv), n)} · max {s(max(yv), n)}")
    ahead = {}
    for a, c in CLUSTER_PATH_PAIRS:
        part = []
        for o, n in (("availability", 2), ("season_end_leftover_pct", 2), ("share_wape", 3)):
            f = path_diffs(value[(a, o)], value[(c, o)], n)
            k_ = f["positive"] if HIGHER_IS_BETTER[o] else f["negative"]
            ahead[(a, c, o)] = (k_, f)
            part.append(f"{o} ahead on {k_}/{f['n']} paths (median diff {signed(f['median'], n)})")
        f = ahead[(a, c, "availability")][1]
        print(f"  {a} − {c}: " + " · ".join(part))
        print("    availability difference to one decimal: " + " · ".join(signed(one_decimal(x), 1) for x in f["diffs"])
              + f" | median {signed(one_decimal(f['median']), 1)}")

    ml, lk, fc, lu = (M(v, a) for a in ("cluster_ml", "share_lookalike_uncapped", "share_forecast_uncapped", "lumoda"))
    k2, k3, hd = M(v, "cluster_k2"), M(v, "cluster_k3"), M(v, "cluster_hidden")
    av = lambda a, c: ahead[(a, c, "availability")]  # noqa: E731
    mk, kl = av("cluster_ml", "cluster_k3")[1], av("cluster_k3", "lumoda")[1]
    print(f"CLUSTER QUESTION 7 · Is a plan by cluster better in the Initial Allocation than the store's own history and "
          f"LightGBM; what does a plan by sales volume grade and by Lumoda's groups (region × sales volume grid) give; "
          f"how far ahead is the hidden segment? Path 0 availability: ML cluster {pct(ml['availability'], 1)} "
          f"(lookalike {pct(lk['availability'], 1)}, {signed(diff1(lk['availability'], ml['availability']), 1)} pts, "
          f"{direction1(ml['availability'], lk['availability'])}; forecast {pct(fc['availability'], 1)}, "
          f"{signed(diff1(fc['availability'], ml['availability']), 1)} pts, {direction1(ml['availability'], fc['availability'])})"
          f" · share WAPE ML {s(ml['share_wape'], 3)} / lookalike {s(lk['share_wape'], 3)} / forecast "
          f"{s(fc['share_wape'], 3)} · sales volume grade {pct(k2['availability'], 1)} (Lumoda {pct(lu['availability'], 1)}, "
          f"{signed(diff1(lu['availability'], k2['availability']), 1)} pts)"
          f" · Lumoda's groups (region × sales volume grid) {pct(k3['availability'], 1)} (against Lumoda's store plan "
          f"{signed(diff1(lu['availability'], k3['availability']), 1)} pts, {direction1(k3['availability'], lu['availability'])}; "
          f"ML cluster against the grid {signed(diff1(k3['availability'], ml['availability']), 1)} pts, "
          f"{direction1(ml['availability'], k3['availability'])})"
          f" · hidden segment {pct(hd['availability'], 1)} ({signed(diff1(ml['availability'], hd['availability']), 1)} pts "
          f"from ML)"
          f" · on the paths ML is ahead in availability of lookalike on {av('cluster_ml', 'lookalike')[0]}/"
          f"{av('cluster_ml', 'lookalike')[1]['n']}, of forecast on {av('cluster_ml', 'forecast')[0]}/"
          f"{av('cluster_ml', 'forecast')[1]['n']}, of Lumoda on {av('cluster_ml', 'lumoda')[0]}/"
          f"{av('cluster_ml', 'lumoda')[1]['n']} paths; the hidden segment ahead of ML on {av('cluster_hidden', 'cluster_ml')[0]}/"
          f"{av('cluster_hidden', 'cluster_ml')[1]['n']} paths (median diff "
          f"{signed(one_decimal(av('cluster_hidden', 'cluster_ml')[1]['median']), 1)} pts)"
          f" · on the paths the ML cluster against Lumoda's groups is {path_direction(mk)} (median diff "
          f"{signed(one_decimal(mk['median']), 1)} pts); Lumoda's groups against Lumoda's store plan {path_direction(kl)} "
          f"(median diff {signed(one_decimal(kl['median']), 1)} pts)")

    # conservation
    U = v.rule["u_units"] if v.rule else None
    for _, name in CLUSTER_ARMS:
        e, o = R(v, name), M(v, name)
        c = e.get("resolution", {})
        b = gk[name.removeprefix("cluster_")]
        ch = kk["choice"][name.removeprefix("cluster_")]
        ek += [(f"CLUSTER: {name} t = 0, uncapped, Lumoda replenishment, reactive schedule",
                c.get("arm") == "cluster" and c.get("hold") == 0.0 and c.get("cap") is False and c.get("repl") == "lumoda"
                and not c.get("schedule") and c.get("path") == 0),
               (f"CLUSTER: {name} the engine did not clip", o["clipped_units"] == 0),
               (f"CLUSTER: {name} shipped ⌊U⌋ (initial allocation = U, what the cap left 0)",
                U is not None and int(o["initial_allocation_units"]) == U and o["cap_left_units"] == 0),
               (f"CLUSTER: {name} with the calibration's choice (first level, minimum sample)",
                (b["start"], b["min_count"]) == (ch["start"], ch["min_count"])),
               (f"CLUSTER: {name} clusters from clusters.json (path 0)", b["clustering"]["source"] == "clusters.json"),
               (f"CLUSTER: {name} the run's clusters are today's clusters.json's (partition identity)",
                bool(ag) and b["clustering"]["identity"] == ag.get("identity", {}).get(name.removeprefix("cluster_"))
                and (name != "cluster_ml"
                     or b["clustering"].get("recommendation_identity") == ag.get("recommendation_identity")))]
        ek += _cluster_checks(kd.get(name), name, b.get("share"))
    for name, key in game.EXISTING_KEYS.items():
        ek.append((f"CLUSTER: the key of the existing run {name} did not change", R(v, name)["key"] == key))
    ek += cluster_calibration_freshness(v)
    ek.append(("CLUSTER: cluster_k1, cluster_k2 on path 0 only (not on the paths)",
               not any(k in PATH0_ONLY_CLUSTERS for p in p_order for k in pl[p].get("runs", {}))))
    for p in p_order:
        if int(p) == 0:
            continue
        eq = pl[p]["runs"]["equal"]["metrics"]
        for short in game.PATH_CLUSTER_ARMS:
            e = pl[p]["runs"][short]
            ek += [(f"CLUSTER: path {p} {short} the engine did not clip, ⌊U⌋ (the same initial allocation as the equal arm)",
                    e["metrics"]["clipped_units"] == 0 and e["metrics"]["cap_left_units"] == 0
                    and e["metrics"]["initial_allocation_units"] == eq["initial_allocation_units"]),
                   (f"CLUSTER: path {p} {short} clusters rebuilt from the path's tables",
                    e["cluster"]["clustering"]["source"].startswith("rebuilt"))]
            ek += _cluster_checks(kd.get(e["name"]), f"path {p} {short}", e["cluster"].get("share"))


def cluster_calibration_freshness(v) -> list[tuple[str, bool]]:
    """The freshness of `output/cluster_calibration.json` (the file has no key; from the recorded fields): the
    choice the grid run used (game.json `cluster_calibration`) equals the file's; the calibration season and
    decision day equal calibration.json's and the clustering case's `CALIBRATION_DECISION_DAY`; the grid and
    the hierarchy are today's constants; the table is complete and every structure's choice is its table's
    smallest WAPE (today's form: `level_full`)."""
    cl_constants = report_b._clustering("constants")
    cl_share = report_b._clustering("cluster_share")
    kk, cal = v.cluster_cal or {}, v.cal or {}
    t = pd.DataFrame(kk.get("table", []))
    grid = {"start": list(game.CLUSTER_START_GRID), "min_count": list(game.CLUSTER_MIN_COUNT_GRID)}
    n = len(game.CLUSTER_STRUCTURES) * len(grid["start"]) * len(grid["min_count"])
    table_complete = len(t) == n and "level_full" in t and set(t["structure"]) == set(game.CLUSTER_STRUCTURES)
    choice_holds = table_complete and all(
        kk["choice"][st]["wape"] == t.loc[t["structure"] == st, "wape"].min() for st in game.CLUSTER_STRUCTURES)
    return [("CLUSTER: the cluster calibration the grid used is today's cluster_calibration.json",
             (v.game.get("cluster_calibration") or {}).get("choice") == kk.get("choice")),
            ("CLUSTER: the cluster calibration in the calibration season and on its decision day (calibration.json, "
             "CALIBRATION_DECISION_DAY)",
             kk.get("season") == cal.get("season") and kk.get("decision_day") == cal.get("decision_day")
             == cl_constants.CALIBRATION_DECISION_DAY.date().isoformat()),
            ("CLUSTER: the cluster calibration's grid and hierarchy are today's constants",
             kk.get("grid") == grid and kk.get("hierarchy") == [list(d) for d in cl_share.HIERARCHY]),
            ("CLUSTER: the cluster calibration's table is complete, the choices are the table's smallest",
             bool(choice_holds))]


def _cluster_checks(d: dict | None, name: str, inputs_identity: str | None) -> list[tuple[str, bool]]:
    """Conservation lines from a cluster run's log (`report_b.cluster_check`)."""
    if d is None:
        return [(f"CLUSTER: {name} the run log was checked", False)]
    return [(f"CLUSTER: {name} the arm is OracleArm (oracle in the log)",
             d["class_name"] == "initial_allocation.policy.OracleArm" and d["arm"] == "oracle"),
            (f"CLUSTER: {name} the run's share is the dictionary in cluster_shares.json (identity from content) and in "
             "the inputs record",
             d["identity_run"] is not None and d["identity_run"] == d["identity_dict"] == d["identity_log"]
             == inputs_identity),
            (f"CLUSTER: {name} every candidate in its decision is in the dictionary, share > 0 (spec §0/12)",
             d["candidate"] > 0 and d["candidates_in_dict"] == d["candidate"] == d["candidate_positive"]),
            (f"CLUSTER: {name} level −1, no fallback", d["level"] == [-1] and d["fallback"] == 0)]


def narrative_section(v, ek) -> None:
    print("Values that do not come from the data, set for the narrative (an assumption; not presented as an exact "
          "number in the articles):")
    for key, value in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {key}: {value} (the scene of article 1)")


def conservation_section(v, ek) -> None:
    ek.append(("the runs were opened from the cache (the engine did not run)", len(v.opened) > 0))
    n = conservation(ek)
    print(f"  {s(n)} checks held: sales ≤ demand, the engine did not clip the arms, at t = 0 initial allocation + what")
    print("  the cap left = U, published initial allocation = lumoda, rule − clipping = what Lumoda shipped, the extreme cells = the metrics,"
          " the same goods under the fixed schedule, hold-back does not exceed U, t̄, paths = game,")
    print("  story (source runs, cells, plan), the demo file; in the cluster arms ⌊U⌋ and")
    print("  clipping 0, the share's dictionary covers every candidate of the decisions, the keys of the existing runs did not change.")
    print(f"  run cache: the records of {s(len(v.valid))} measured runs and {s(len(v.path_valid))} path runs were "
          f"verified, {s(len(v.opened))} runs opened from the cache (with today's code, v4 file and versions; the engine "
          f"did not run)")


SECTIONS = [
    ("DATA", data_section), ("RULE", rule_section), ("CALIBRATION", calibration_section), ("PATH 0", path0_section),
    ("PATHS", paths_section), ("CAP", cap_section), ("FIXED SCHEDULE", fixed_schedule_section),
    ("HOLD-BACK", hold_section), ("STRATEGY", strategy_section), ("ACCURACY", accuracy_section),
    ("SIZES", sizes_section), ("STORY", story_section), ("DEMO", demo_section), ("CLUSTER", cluster_section),
    ("NARRATIVE ASSUMPTIONS", narrative_section), ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; conservation last (AssertionError if it fails). In final mode a missing
    input is treated like a conservation failure (stdout empty); in a draft the section is cut with a
    "[missing: …]" line."""
    print("Initial Allocation (allocation) — v4 report. Source: the game runs (output/runs, output/game.json), the "
          "paths (output/paths.json), calibration, story, the published v4 tables.")
    ek: list = []
    for name, f in SECTIONS:
        heading(name)
        try:
            f(v, ek)
        except Missing as e:
            if not v.draft:
                raise AssertionError(f"{name}: {e}") from e
            print(f"  [missing: {', '.join(e.names)}] the rest of the section was not printed")
    if v.draft:
        print(f"\nDRAFT: {s(len(v.missing))} missing inputs (this output cannot be a source for the articles):")
        for e in v.missing:
            print(f"  {e}")
    conservation(ek)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--draft", action="store_true", help="a format check with missing inputs (exit 2)")
    a = p.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            v = report_b.prepare(draft=a.draft)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    code, text = buffered(lambda: body(v))
    if code:
        return code
    sys.stdout.write(text)
    return 2 if v.draft else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
