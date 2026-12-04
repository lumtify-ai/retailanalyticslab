"""EVERY number to be published in the Warehouse to Store series (6 articles,
`/replenishment/warehouse-to-store/`) is printed from here (v4).

    cd cases\\warehouse-to-store
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt

Standing rule: a new number enters an article only after it is added here; the shared
number check (`..\\..\\.venv\\Scripts\\python -m retail_analytics.number_check --articles
..\\..\\site\\src\\content\\article\\replenishment\\warehouse-to-store --report output\\report.txt`)
checks that every number in the articles appears in this output. Numbers are printed in
English (thousands comma, decimal point, `12.3%`, `−0.32`, money as `TRY 12,503`). Invented
numbers are forbidden; hand-set narrative numbers live only in NARRATIVE ASSUMPTIONS and are
labelled there. The report prints calendar dates (traceability); the articles print no
dates or years, they speak relative to the season.

Sections (`SECTIONS`, in this order; spec §5 + Ruling R33):

    DATA                  stores, option and pair counts, the number of decisions, arrival days, the first week's sales
    DC                    buy levels (the realised initial buy, its share of plan), the ledger's carton / loose
                          split, the DC at the window's end, the NOS / Basic pool, the reconciliation items
    CALIBRATION           target availability, families, pack rules, reference cap, special-day factors
    PATH 0                every metric of every run
    LUMODA AND THE RULE   R33: the availability–store stock frontier, the gap at equal stock, its diagnosis
    PATHS                 5 demand paths, decomposition (forecast / policy effect), "on how many paths ahead", LightGBM
    LINE BREAKDOWN        buy level, demo, arms
    CARTONS AND CAP       pack rules, no cartons, the cap sweep, the cap at which the constraint stops binding
    PRIORITY              cover / need / equal, at two buy levels; the scarcity decision
    RULE TARGET           target / true demand, the pairs the floor binds, sum against max; the first Monday
    CENSORING             the correction's effect on the target (the outcome effect not measured), the story's empty shelf
    SIMPLE                the rule with the decision-time Simple forecast
    STORY                 the scene, the check by store, that morning's DC stock
    DEMO                  27 combinations
    NARRATIVE ASSUMPTIONS
    CONSERVATION

The report is written to a buffer first; if conservation fails or an input is missing (a
run not in the cache, a record not written with today's code) not a line goes to stdout,
the message to stderr, exit code 1. Every difference, ratio and interpolated value printed
is computed from the printed operands (`shown`, `diff`, `ratio`, `interpolate`). Measured
times are not printed: two runs with the same input are byte for byte the same. Inputs and
computations in `report_b.py` (it does not run the engine; from the cache).

Every line carries the same numbers in the same order as the Turkish report's line
(`tests/test_parity.py`); row orders that come from sorting ids or labels follow the Turkish
order (`report_b.group_key`, `retail_analytics.order`).
"""

import argparse
import contextlib
import io
import math
import statistics
import sys
import warnings

import numpy as np
import pandas as pd
from retail_analytics import order

import report_b
from warehouse_to_store import constants, need

warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)

OUTPUT = constants.OUTPUT

# Hand-set numbers of the story (article 1): not from the data. If a value changes it is
# written to the log.
#   veli_entry_time   the time Veli entered the request ("at eight in the morning")
#   ali_entry_time    the time Ali reached the same row
NARRATIVE_ASSUMPTIONS = {"veli_entry_time": "08:00", "ali_entry_time": "08:40"}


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
    return text if text.startswith("−") or _is_zero(text) else "+" + text


def try_(x, decimals: int = 0) -> str:
    """A TRY amount: TRY 7,673,800."""
    return "—" if _none(x) else f"TRY {s(x, decimals)}"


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


def interpolate(x, x1, y1, x2, y2, decimals_x: int = 0, decimals_y: int = 2) -> float:
    """The y of x on the line (x1, y1)–(x2, y2); all as printed. x outside the range:
    ValueError (no extrapolation)."""
    x, x1, x2 = (shown(v, decimals_x) for v in (x, x1, x2))
    y1, y2 = shown(y1, decimals_y), shown(y2, decimals_y)
    if not min(x1, x2) <= x <= max(x1, x2) or x1 == x2:
        raise ValueError(f"{x} outside the range ({x1}, {x2})")
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def unbound_cap(points, unconstrained_avail: float, threshold: float = 1.0, decimals: int = 2):
    """Spec §3.5: the smallest sweep point (cap multiple; ∞ = infinite cap, constrained) whose
    availability comes within `threshold` points of the unconstrained one. Values as
    printed; None if there is none."""
    for mult, avail in sorted(points, key=lambda n: n[0]):
        if abs(shown(avail, decimals) - shown(unconstrained_avail, decimals)) <= threshold:
            return mult
    return None


def path_diffs(a: list, b: list, decimals: int) -> dict:
    """a − b per path (from the printed values), its median and the direction counts."""
    f = [diff(bb, aa, decimals) for aa, bb in zip(a, b)]
    return {"diffs": f, "median": shown(statistics.median(f), decimals), "positive": sum(v > 0 for v in f),
            "negative": sum(v < 0 for v in f), "n": len(f)}


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text) or, if conservation breaks, (1, "") and
    the message to stderr."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    return 0, buf.getvalue()


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; the failing ones by name in an AssertionError. Returns: the
    number of checks."""
    if not checks:
        raise AssertionError("conservation: no checks at all")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


def target_checks(h: report_b.TargetResult, tolerance: float = report_b.TARGET_TOLERANCE) -> list[tuple[str, bool]]:
    """The rebuilt physical target within `tolerance` (relative) of the arm's logged target
    (every Monday)."""
    r = np.abs(h.new_target / h.logged_target - 1)
    return [(f"{h.name}: rebuilt target = log (within {100 * tolerance:g}%, {len(r)} Mondays)",
             bool(len(r) > 0 and (r <= tolerance).all()))]


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------

def R(v, name: str) -> dict:
    return v.game["runs"][name]


def M(v, name: str) -> dict:
    return R(v, name)["metrics"]


def L(v, name: str) -> dict:
    return {r["line"]: r for r in R(v, name)["line"]}


LINES = ("Collection", "NOS", "Basic", "Outlet")
ARM_NAME = {"lumoda_unconstrained": "Lumoda unconstrained (published world)", "lumoda_ref": "Lumoda constrained",
            "rule_ref": "rule (fixed 4-unit floor)", "rule_horizon_14": "rule, ros 14-day floor",
            "rule_horizon_21": "rule, ros 21-day floor", "rule_horizon_28": "rule, ros 28-day floor",
            "forecast_floor_ref": "LightGBM + floor", "forecast_ref": "LightGBM only",
            "rule_simple_ref": "rule, decision-time Simple forecast", "rule_ss_ros": "rule, ros 6-day floor",
            "rule_ss_statistical": "rule, statistical floor"}

FORMAT = {  # metric → (kind, decimals): y percentage, s number, t TRY
    "availability": ("y", 2), "demand_units": ("s", 0), "sales_units": ("s", 0), "lost_sales_rate": ("y", 2),
    "substitution_share": ("y", 1), "permanent_loss_rate": ("y", 2), "shipped_units": ("s", 0),
    "loose_units": ("s", 0), "carton_count": ("s", 0), "carton_units": ("s", 0), "picking_cost_try": ("t", 0),
    "loose_fill_mean": ("y", 1), "loose_fill_peak": ("y", 1), "cap_bound_weeks_pct": ("y", 1),
    "week_count": ("s", 0), "cut_share_pct": ("y", 1), "dc_empty_loss_share_pct": ("y", 1),
    "store_stock_end": ("s", 0), "in_stock_pairs": ("s", 0), "empty_pairs": ("s", 0), "broken_pairs": ("s", 0),
    "broken_pair_share_pct": ("y", 1), "size_deviation": ("s", 1), "days_to_sale": ("s", 1),
    "shipped_sold": ("s", 0), "shipped_unsold": ("s", 0), "fifo_negative_units": ("s", 0),
    "physical_sales_units": ("s", 0), "str": ("y", 1),
}


def b(name: str, x) -> str:
    kind, n = FORMAT.get(name, ("s", 2))
    return pct(x, n) if kind == "y" else try_(x, n) if kind == "t" else s(x, n)


def floor_text(ss: dict) -> str:
    """The safety stock family's text: fixed 4 units, ros 6 days, statistical Z = 1.65 (the
    value not used)."""
    if ss["family"] == "statistical":
        return "floor statistical Z = 1.65"
    return f"floor {ss['family']} {s(ss['value'])} {'units' if ss['family'] == 'fixed' else 'days'}"


def _settings_text(k: dict) -> str:
    a = k.get("settings")
    if a is None:
        return "Lumoda's rule, no constraint (the engine's proportional cut)"
    pack = a["pack"]
    pack_t = "no carton requirement" if a["unconstrained"] else (
        "no cartons" if pack["name"] == "none" else f"pack rule {pack['name']}")
    cap = "no cap" if a["cap"] == "inf" else f"cap {s(a['cap'])}"
    part = [f"buy {s(100 * k['buy_level'])}%", pack_t, cap]
    if k["arm"] in ("rule", "rule_simple", "forecast_floor"):
        part.append(floor_text(a["safety_stock"]))
    elif k["arm"] == "forecast":
        part.append("no floor")
    part.append("priority proportional (Lumoda's request)" if k["arm"] == "lumoda" else f"priority {a['priority']}")
    return " · ".join(part)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def data_section(v, ex) -> None:
    pb = v.published
    m = pb.stores
    ist = int(m["istanbul"].sum())
    print("Source: the published v4 tables (Lumoda's world, no constraint) and the world's public fields.")
    print(f"stores: {s(len(m))} physical + 1 online; Istanbul (Ali) {s(ist)}, Anatolia (Veli) {s(len(m) - ist)}")
    mon = report_b.mondays()
    days = (constants.GAME_END - constants.GAME_START).days + 1
    print(f"game window: {s(days)} days (the first four months of the autumn-winter season), {s(len(mon))} "
          "decision Mondays")
    sub("options active in the window (line)")
    total = 0
    for _, r in pb.active_options.iterrows():
        print(f"  {r['line']:<11}{s(r['options']):>6}")
        total += int(r["options"])
    print(f"  {'total':<11}{s(total):>6}")
    sub("physical store–option pairs on sale (the option on sale, the store open; per Monday)")
    c = list(v.on_sale.values())
    print(f"  mean {s(np.mean(c))} · lowest {s(min(c))} · highest {s(max(c))} · over {s(len(c))} Mondays "
          f"{s(sum(c))} decisions in all")
    print(f"  first Monday {s(c[0])} · last Monday {s(c[-1])}")
    sub("replenishment from the DC to physical stores in the window (published, Lumoda)")
    print(f"  {'line':<11}{'units':>12}{'pairs':>8}{'shipment rows':>15}")
    for _, r in pb.repl.iterrows():
        print(f"  {r['line']:<11}{s(r['units']):>12}{s(r['pairs']):>8}{s(r['rows']):>15}")
    print(f"  {'total':<11}{s(pb.repl['units'].sum()):>12}{s(pb.repl['pairs'].sum()):>8}{s(pb.repl['rows'].sum()):>15}")
    sub("lead time (replenishment, from departure to the store)")
    ar = pb.arrival
    at = int(ar["units"].sum())
    for _, r in ar.iterrows():
        print(f"  {s(r['days'])} {'day' if int(r['days']) == 1 else 'days'}: {s(r['units'])} units "
              f"({y(int(r['units']) / at)})")
    print(f"  initial allocation in the window (new waves, by pack): {s(pb.initial_allocation)} units")
    sub("the 7 days before the first decision Monday (the decision day excluded), physical store sales")
    print(f"  store–option pairs with sales {s(pb.last7['pairs'])} · sales {s(pb.last7['units'])} units "
          f"(clean sales, returns not netted; the result of the article's SQL block)")
    ex += [("arrivals total ≤ replenishment total", at <= int(pb.repl["units"].sum())),
           ("pairs on sale > 0 every Monday", min(c) > 0)]


def dc_section(v, ex) -> None:
    sub("buy levels: the realised initial buy of the AW25 seasonal options")
    print("  (the buy level applies to the demand forecast; the MOQ floor and rounding to a multiple of 10 come after)")
    full = int(v.initial_buy[1.0]["units"].sum())
    pl = v.plan.set_index("line")
    plan_total = float(pl["plan"].sum())
    print(f"  season plan (launch to markdown; the world's plan summary): {s(plan_total)} units (" + " · ".join(
        f"{ln} {s(r['options'])} options {s(r['plan'])} units" for ln, r in pl.iterrows()) + ")")
    for buy in (0.4, 0.7, 1.0):
        t = v.initial_buy[buy]
        tot = int(t["units"].sum())
        row = " · ".join(f"{r['line']} {s(r['options'])} options {s(r['units'])} units "
                         f"({pct(100 * ratio(r['units'], pl.loc[r['line'], 'plan']), 1)} of plan)" for _, r in t.iterrows())
        print(f"  buy {s(100 * buy)}%: {s(tot)} units = {pct(100 * ratio(tot, plan_total), 1)} of plan; "
              f"ratio to the 100% level {pct(100 * ratio(tot, full), 1)} ({row})")
    sub("shadow ledger, the game's first Monday (carton / loose split, the loose share per line)")
    for buy in (0.4, 0.7, 1.0):
        d = v.ledger_start[buy]
        tot = d["rec_closed_units"] + d["rec_loose_units"]
        print(f"  buy {s(100 * buy)}%: DC {s(tot)} units = closed {s(d['rec_closed_cartons'])} cartons "
              f"({s(d['rec_closed_units'])} units) + loose {s(d['rec_loose_units'])} units "
              f"(loose {pct(100 * ratio(d['rec_loose_units'], tot))})")
    sub("DC stock on the window's last day (line)")
    for name in ("rule_ref", "rule_a040_priority_cover", "lumoda_ref"):
        t = v.dc_end[name]
        row = " · ".join(f"{r['line']} {s(r['units'])} (SKUs at 0 {s(r['empty'])}/{s(r['skus'])})" for _, r in t.iterrows())
        print(f"  {name}: {row}")
    sub("the NOS + Basic DC pool (published, window Mondays)")
    nb = v.published.nb_dc
    print(f"  mean {s(nb['units'].mean())} units · lowest {s(nb['units'].min())} · highest {s(nb['units'].max())} · "
          f"share of SKUs at 0 mean {y(nb['empty_share'].mean())}")
    sub("the shadow ledger's reconciliation items (rule_ref, the total of the 17 reconciliations after the first Monday)")
    u = v.rec.iloc[1:]
    items = (
        ("delivered_units", "supplier deliveries (from the open orders falling due; they come in cartons, the loose "
                            "share goes loose)"),
        ("delivered_closed_cartons", "  of which to closed cartons (cartons)"),
        ("delivered_loose_units", "  of which to loose (units)"),
        ("own_shipped_units", "the arm's own dispatch (the previous Monday)"),
        ("online_units", "online sales (from the DC; loose first, not counted against the cap)"),
        ("initial_allocation_closed_units", "initial allocation (new waves; from closed cartons)"),
        ("initial_allocation_loose_units", "the part of the initial allocation taken from loose as no closed "
                                           "carton was left"),
        ("outlet_units", "outlet transfer (loose first)"),
        ("unexplained_plus_units", "unexplained plus (returns, closure returns, end-of-season recall; to loose)"),
        ("unexplained_minus_units", "unexplained minus (quality rejection, opening transfer; loose first)"),
        ("opened_cartons", "cartons the ledger opened for the outflows outside the policy"),
    )
    for a, note in items:
        print(f"  {s(u['rec_' + a].sum()):>12}  {note}")
    last = v.rec.iloc[-1]
    print(f"  ledger at the window's end: closed {s(last['rec_closed_cartons'])} cartons "
          f"({s(last['rec_closed_units'])} units), loose {s(last['rec_loose_units'])} units (before dispatch)")
    i = int(np.argmax(u["rec_unexplained_plus_units"].to_numpy()))
    r = u.iloc[i]
    previous, mon = pd.Timestamp(r["date"]) - pd.Timedelta(days=7), pd.Timestamp(r["date"])
    recall = v.recall[(previous, mon)]
    print(f"  largest unexplained plus: Monday {report_b._ts(mon).date()} {s(r['rec_unexplained_plus_units'])} "
          f"units; the end-of-season recall arriving at the DC the same week {s(recall)} units (the ending season's "
          f"Collection leftover returns from the stores to the DC; it has no recorder, so the ledger writes it as "
          f"unexplained plus)")
    print("  note: plus and minus flows of the same SKU in the same week net out in the reconciliation; the items "
          "are a lower bound of the gross flows.")
    ex += [("the end-of-season recall explains the largest unexplained plus (recall ≤ plus, recall ≥ half the plus)",
            0.5 * r["rec_unexplained_plus_units"] <= recall <= r["rec_unexplained_plus_units"])]
    for buy in (0.4, 0.7):
        ex.append((f"buy {s(100 * buy)}%'s initial buy below the 100% level",
                   int(v.initial_buy[buy]["units"].sum()) < full))


def calibration_section(v, ex) -> None:
    k = v.cal
    print("Window: the same season one year before the game (as long as the game window, without leaks), path 0, "
          "buy 100%.")
    tab = pd.DataFrame(k["table"])
    tgt = tab[tab["stage"] == "target"].iloc[0]
    print(f"target availability: {pct(k['target_availability'], 2)} (the statistical family's unconstrained run; "
          f"store stock {s(tgt['store_stock_end'])})")
    print(f"reference cap: {s(k['cap'])} units/week = ⌊{s(constants.CAP_RATIO, 2)} × Lumoda's weekly mean "
          f"replenishment units in the calibration window {s(v.published.cal_mean, 1)}⌋")
    sub("safety stock families (unconstrained: no cap, no carton requirement)")
    for _, r in tab[tab["stage"].isin(["fixed", "ros"])].iterrows():
        print(f"  {r['family']:<11}{s(r['value']):>4}: availability {pct(r['availability'], 2)} · store stock "
              f"{s(r['store_stock_end'])} · shipped {s(r['shipped_units'])}")
    ss = k["safety_stock"]
    print(f"  chosen: fixed {s(ss['fixed']['value'])} units, ros {s(ss['ros']['value'])} days (nearest the target); "
          f"statistical Z = 1.65 (95% service level; no parameter)")
    choice = {a: tab[(tab["family"] == a) & (tab["value"] == ss[a]["value"]) & (tab["pack"] == "unconstrained")].iloc[0]
              for a in ("fixed", "ros", "statistical")}
    for a, r in choice.items():
        print(f"  {a}: availability {pct(r['availability'], 2)} · store stock {s(r['store_stock_end'])}")
    print(f"  family choice (the least stock at the same target): {k['chosen_family']}")
    sub("pack rules (reference cap, the chosen family; the cheapest within 1 point of the best)")
    for _, r in tab[tab["stage"].str.startswith("pack")].iterrows():
        par = f"α {s(r['alpha'], 1)} β {s(r['beta'])}" if r["pack"] == "A" else f"γ {s(r['gamma'], 2)}"
        print(f"  {r['pack']} ({par}, floor {r['family']}): availability {pct(r['availability'], 2)} · picking "
              f"{try_(r['picking_cost_try'])} · cartons {s(r['carton_count'])} · loose {s(r['loose_units'])}")
    kp = k["pack"]
    print(f"  chosen: {k['chosen_pack']} (α {s(kp['A']['alpha'], 1)}, β {s(kp['A']['beta'])}); "
          f"B (γ {s(kp['B']['gamma'], 2)}); C = A ∧ B not calibrated (R27: C ⊆ B, it cannot exceed B's availability), "
          f"measured in the game; A's α at the grid's lower end (R26)")
    sub("special-day factors (the run's history up to the window start; category, physical stores)")
    fac = v.factors
    # the categories in the Turkish order (Aksesuar, Alt Giyim, Dış Giyim, Elbise & Tulum, Üst Giyim)
    for name in order.sort("category", (a for a in fac if "|" not in a)):
        print(f"  {name:<20} public holiday {s(fac[name], 2)} · Black Friday {s(fac.get(name + need.BF_SUFFIX), 2)}")
    print("  (factor: that day's category sales ÷ the mean of the normal days on the same weekday within ±14 days)")
    ex.append(("reference cap = ⌊ratio × weekly mean⌋",
               k["cap"] == math.floor(constants.CAP_RATIO * v.published.cal_mean)))


METRIC_ORDER = tuple(FORMAT)


def path0_section(v, ex) -> None:
    print("Every metric of every run (path 0 = the published world; window, physical stores). Broken pairs always")
    print("with the in-stock and empty pair counts; availability = the share of demand cell-days with goods on the shelf.")
    group = None
    for name, k in v.game["runs"].items():
        if k["group"] != group:
            group = k["group"]
            sub(f"group: {group}")
        o = k["metrics"]
        print(f"  {name}  [{k['arm']}; {_settings_text(k)}]")
        part = [f"{a}={b(a, o[a])}" for a in METRIC_ORDER if a in o]
        for i in range(0, len(part), 6):
            print("    " + " · ".join(part[i:i + 6]))
        ex += [(f"{name}: sales ≤ demand", o["sales_units"] <= o["demand_units"]),
               (f"{name}: no negative FIFO time", o["fifo_negative_units"] == 0),
               (f"{name}: measured with today's measurement code", k["measure_code"] == v.measure_code)]
        if k["arm"] != "lumoda_unconstrained":
            ex.append((f"{name}: the arm's log = shipments (the engine did not cut)", k["shipment_diff"] == 0))


def _frontier_row(v, name) -> dict:
    o = M(v, name)
    return {"name": name, "avail": o["availability"], "stock": o["store_stock_end"], "mean": v.mean_stock[name],
            "to_sale": o["days_to_sale"], "try": o["picking_cost_try"], "broken": o["broken_pair_share_pct"],
            "shipped": o["shipped_units"], "size": o["size_deviation"], "dc_empty": o["dc_empty_loss_share_pct"]}


def _equal_stock(lum: dict, rules: list[dict], key: str) -> tuple[float | None, tuple | None]:
    """On the rule frontier (sorted by stock) the availability at Lumoda's stock (from the
    printed values)."""
    seq = sorted(rules, key=lambda r: shown(r[key]))
    for a, c in zip(seq[:-1], seq[1:]):
        if shown(a[key]) <= shown(lum[key]) <= shown(c[key]):
            return interpolate(lum[key], a[key], a["avail"], c[key], c["avail"]), (a["name"], c["name"])
    return None, None


def lumoda_section(v, ex) -> None:
    print("R33: Lumoda's current rule (4 weeks of plan, the dead-stock gate) is the baseline. Constrained Lumoda and "
          "the rule")
    print("are compared under the same DC constraint (pack rule A, reference cap) on the availability–store stock "
          "frontier; the rule's")
    print("target horizon was widened with the safety stock (ros × days) without changing the code (R30).")
    sub("frontier (path 0)")
    rows = [_frontier_row(v, name) for name in ("lumoda_unconstrained",) + report_b.FRONTIER_ARMS]
    print(f"  {'arm':<40}{'avail.':>8}{'stock end':>11}{'mean stock':>12}{'to sale':>9}{'picking TRY':>13}"
          f"{'broken %':>10}{'size dev.':>11}{'shipped':>12}")
    for r in sorted(rows, key=lambda r: r["stock"]):
        print(f"  {ARM_NAME[r['name']]:<40}{pct(r['avail'], 2):>8}{s(r['stock']):>11}{s(r['mean']):>12}"
              f"{s(r['to_sale'], 1):>9}{s(r['try']):>13}{pct(r['broken'], 1):>10}{s(r['size'], 1):>11}"
              f"{s(r['shipped']):>12}")
    lum = next(r for r in rows if r["name"] == "lumoda_ref")
    ref = next(r for r in rows if r["name"] == "rule_ref")
    rules = [r for r in rows if r["name"].startswith("rule")]
    total = diff(ref["avail"], lum["avail"], 2)
    print(f"  Lumoda constrained − rule reference: {signed(total, 2)} points of availability; stock end "
          f"{signed(diff(ref['stock'], lum['stock']))} units ({pct(100 * (ratio(lum['stock'], ref['stock']) - 1), 1)}); "
          f"days to sale {s(lum['to_sale'], 1)} / {s(ref['to_sale'], 1)} days; picking TRY "
          f"{signed(diff(ref['try'], lum['try']))}")
    for key, label in (("stock", "store stock at the window's end"), ("mean", "mean store stock over the window")):
        yb, between = _equal_stock(lum, rules, key)
        if yb is None:
            print(f"  equal {label}: Lumoda's stock is outside the rule frontier (no extrapolation)")
            continue
        eq = shown(yb, 2)
        print(f"  equal {label} ({s(lum[key])}): linear between {between[0]} and {between[1]} on the rule frontier → "
              f"{pct(eq, 2)}; Lumoda {pct(lum['avail'], 2)}: gap at equal stock {signed(diff(eq, lum['avail'], 2), 2)} "
              f"points; {signed(diff(ref['avail'], eq, 2), 2)} points of the total gap from the stock level")
    sub("Lumoda constrained − rule reference on 5 paths (availability, points)")
    pt = v.paths["paths"]
    f = path_diffs([pt[p]["runs"]["lumoda_ref"]["metrics"]["availability"] for p in sorted(pt)],
                   [pt[p]["runs"]["rule_ref"]["metrics"]["availability"] for p in sorted(pt)], 2)
    print(f"  {' · '.join(signed(x, 2) for x in f['diffs'])}; median {signed(f['median'], 2)}; "
          f"Lumoda ahead {f['positive']}/{f['n']}")

    sub("diagnosis (R33): share of demand cell-days, availability, loss and broken pairs, by group")
    print("  The initial allocation (the new waves' first shipment by pack) is Lumoda's in every arm; the arms differ")
    print("  only in replenishment. Availability and loss are printed with two decimals, contributions with three;")
    print("  group totals from the printed contributions, the total gap from the printed availabilities (the "
          "difference only rounding).")
    arms = ("lumoda_unconstrained", "lumoda_ref", "rule_ref", "rule_horizon_21", "rule_horizon_28", "forecast_floor_ref",
            "forecast_ref", "rule_simple_ref")
    against = ("rule_horizon_21", "rule_horizon_28", "rule_ref")
    label = {"launch": "launch group (launched in the window = AW25 waves 2–3, launched during the game; age by the "
                       "row's day)",
             "line_half": "line × half of the window (weeks 1–9 / 10–18)",
             "line_size": "line × size (core: size order 2–4)",
             "week": "window week (week n: the 7 days from the n-th decision Monday)"}
    mon = report_b.mondays()
    contrib_printed: dict = {}
    for sl in ("launch", "line_half", "line_size", "week"):
        print(f"\n  {label[sl]}")
        tabs = {a: v.diagnosis[a][v.diagnosis[a]["slice"] == sl].set_index("group") for a in arms}
        ref_t = tabs["lumoda_ref"]
        nm = (lambda g: f"{g} ({str(mon[int(ref_t.loc[g, 'week'])].date())})") if sl == "week" else (lambda g: g)
        measures = [("availability", lambda t, g: pct(100 * t.loc[g, "available_days"] / t.loc[g, "demand_days"], 2)
                     if g in t.index and t.loc[g, "demand_days"] else "—"),
                    ("lost-sales rate (unmet / demand)", lambda t, g: pct(100 * t.loc[g, "unmet_demand"] / t.loc[g, "demand"], 2)
                     if g in t.index and t.loc[g, "demand"] else "—")]
        for title, fn in measures:
            print(f"    {title}")
            print(f"    {'group':<62}{'share':>7}" + "".join(f"{a:>22}" for a in arms))
            for g in ref_t.index:
                share = ref_t.loc[g, "demand_days"] / ref_t["demand_days"].sum()
                print(f"    {nm(g):<62}{y(share):>7}" + "".join(f"{fn(t, g):>22}" for t in tabs.values()))
        if sl in ("launch", "line_half"):
            kt = {a: v.broken[a][v.broken[a]["slice"] == sl].set_index("group") for a in arms}
            snap = "the last snapshot" if sl == "launch" else "the end of week 9 and the last snapshot"
            print(f"    broken pair share (broken / in-stock pairs; {snap}; age by the snapshot's day)")
            groups = report_b.sort_groups(set().union(*[set(t.index) for t in kt.values()]))
            for g in groups:
                print(f"    {g:<69}" + "".join(
                    f"{(pct(100 * t.loc[g, 'broken'] / t.loc[g, 'in_stock'], 1) + ' (' + s(t.loc[g, 'in_stock']) + ')') if g in t.index and t.loc[g, 'in_stock'] else '—':>22}"
                    for t in kt.values()))
        for rule in against:
            kk = report_b.group_contribution(v.diagnosis["lumoda_ref"][v.diagnosis["lumoda_ref"]["slice"] == sl],
                                             v.diagnosis[rule][v.diagnosis[rule]["slice"] == sl])
            kk["contribution_p"] = [shown(x, 3) for x in kk["contribution"]]
            contrib_printed[(sl, rule)] = kk
            printed_gap = diff(M(v, rule)["availability"], M(v, "lumoda_ref")["availability"], 2)
            print(f"    Lumoda constrained − {rule}, contribution (points): " + " · ".join(
                f"{nm(g)} {signed(x, 3)}" for g, x in zip(kk["group"], kk["contribution_p"])) +
                f" · Σ contribution {signed(sum(kk['contribution_p']), 3)} (printed availability gap "
                f"{signed(printed_gap, 2)})")
    sub("the diagnosis in brief (Lumoda constrained − rule; from the printed contributions)")
    bf = v.bf_week
    for rule in against:
        la = contrib_printed[("launch", rule)]
        lh = contrib_printed[("line_half", rule)]
        kw = contrib_printed[("week", rule)]
        nb = shown(la.loc[la["line"].isin(["NOS", "Basic"]), "contribution_p"].sum(), 3)
        nb2 = shown(lh.loc[lh["line"].isin(["NOS", "Basic"]) & (lh["half"] == "second"), "contribution_p"].sum(), 3)
        lw = shown(la.loc[la["in_window"].astype(bool), "contribution_p"].sum(), 3)
        rest = shown(la.loc[~la["line"].isin(["NOS", "Basic"]) & ~la["in_window"].astype(bool), "contribution_p"].sum(), 3)
        top = shown(nb + lw + rest, 3)
        bfc = shown(kw.loc[kw["week"] == bf, "contribution_p"].sum(), 3)
        print(f"  {rule}: Σ contribution {signed(top, 3)} points (printed gap "
              f"{signed(diff(M(v, rule)['availability'], M(v, 'lumoda_ref')['availability'], 2), 2)}) = NOS + Basic "
              f"{signed(nb, 3)} + the replenishment of the options launched in the window {signed(lw, 3)} + the rest "
              f"of Collection and Outlet {signed(rest, 3)}; NOS + Basic's contribution in the window's second half "
              f"{signed(nb2, 3)}; Black Friday week (week {s(bf + 1)}) contribution {signed(bfc, 3)}")
        ex.append((f"the brief's groups cover every group of the launch slice ({rule})",
                   abs(top - shown(la["contribution_p"].sum(), 3)) < 1e-9))
    print("  reading: the new launches' replenishment does not explain the gap at equal stock (the initial allocation "
          "is shared); the gap is in NOS and")
    print("  Basic, in the window's second half. Its cause does not come out of this report (requesting at size "
          "level is a candidate, not measured).")
    sub("NOS + Basic DC stock (the 9 Mondays of the window's second half): is the DC empty?")
    for name in ("lumoda_ref", "rule_ref", "rule_horizon_28"):
        d = v.nb_dc[name].iloc[9:]
        print(f"  {name}: mean {s(d['units'].mean())} units · share of SKUs at 0 mean {y(d['empty_share'].mean(), 2)}")
    print("  DC-empty loss share (outside this heading's scope: the whole window, every line, physical stores; the "
          "share of the unmet demand while the SKU's DC stock was 0): " + " · ".join(
              f"{a} {pct(M(v, a)['dc_empty_loss_share_pct'], 1)}"
              for a in ("lumoda_ref", "rule_ref", "rule_horizon_21", "rule_horizon_28")))
    sub("line breakdown (frontier arms)")
    for name in ("lumoda_ref", "rule_ref", "rule_horizon_21", "rule_horizon_28"):
        li = L(v, name)
        print(f"  {name:<16}" + " · ".join(f"{ln} {pct(li[ln]['availability'], 1)} (stock {s(li[ln]['store_stock_end'])}, "
                                          f"shipped {s(li[ln]['shipped_units'])})" for ln in LINES))
    for a in arms:
        o = M(v, a)
        t_all = v.diagnosis[a]
        for sl in sorted(set(t_all["slice"]), key=report_b.slice_key):
            t = t_all[t_all["slice"] == sl]
            ex += [(f"diagnosis {a} {sl}: Σ demand = metric", int(t["demand"].sum()) == int(o["demand_units"])),
                   (f"diagnosis {a} {sl}: Σ available / Σ demand days = availability",
                    abs(100 * t["available_days"].sum() / t["demand_days"].sum() - o["availability"]) < 1e-9)]
        for sl in ("launch", "line_half"):
            t = v.broken[a][v.broken[a]["slice"] == sl]
            if sl == "line_half":
                t = t[t["group"].str.endswith(report_b.HALVES["second"])]
            ex.append((f"broken table {a} {sl}: Σ in stock, Σ broken in the last snapshot = metric",
                       int(t["in_stock"].sum()) == int(o["in_stock_pairs"]) and int(t["broken"].sum()) == int(o["broken_pairs"])))
    for (sl, rule), kk in contrib_printed.items():
        ex.append((f"contributions total = availability gap ({sl}, {rule})",
                   abs(kk["contribution"].sum() - (M(v, "lumoda_ref")["availability"] - M(v, rule)["availability"])) < 1e-6))


PATH_METRICS = (("availability", 2), ("lost_sales_rate", 2), ("store_stock_end", 0), ("picking_cost_try", 0),
                ("days_to_sale", 1), ("broken_pair_share_pct", 1))


def paths_section(v, ex) -> None:
    pt = v.paths["paths"]
    order_p = sorted(pt, key=int)
    print(f"{s(len(order_p))} demand paths: path 0 the published world, path p > 0 another customer stream in the "
          "same world (the demand seed); on each path LightGBM is retrained on that path's history, the calibration "
          "is path 0's.")
    for p in order_p:
        t = pt[p]["forecast"]
        print(f"  path {p}: LightGBM training rows {s(t['rows'])} · validation Poisson deviance "
              f"{s(t['validation_deviance'], 3)} (last week {s(t['validation_deviance_lag1'], 3)}, 4-week mean "
              f"{s(t['validation_deviance_mean4'], 3)})")
    arms = v.paths["arms"]
    for metric, n in PATH_METRICS:
        sub(f"{metric} (paths 0 … {order_p[-1]}; min / median / max from the printed values)")
        for arm in arms:
            d = [pt[p]["runs"][arm]["metrics"][metric] for p in order_p]
            yv = [shown(x, n) for x in d]
            print(f"  {arm:<21}" + " · ".join(s(x, n) for x in d) +
                  f"  | min {s(min(yv), n)} · median {s(statistics.median(yv), n)} · max {s(max(yv), n)}")
    sub("decomposition (spec §4.6): forecast effect = forecast_floor − rule (the same floor); policy effect = "
        "forecast − forecast_floor")
    med = {}
    for component, (a, c) in {"forecast": ("forecast_floor_ref", "rule_ref"),
                              "policy": ("forecast_ref", "forecast_floor_ref")}.items():
        for metric, n in (("availability", 2), ("lost_sales_rate", 2), ("store_stock_end", 0), ("picking_cost_try", 0)):
            f = path_diffs([pt[p]["runs"][a]["metrics"][metric] for p in order_p],
                           [pt[p]["runs"][c]["metrics"][metric] for p in order_p], n)
            med[(component, metric)] = f["median"]
            print(f"  {component} · {metric}: " + " · ".join(signed(x, n) for x in f["diffs"]) +
                  f" | median {signed(f['median'], n)} · plus {f['positive']}/{f['n']} · minus {f['negative']}/{f['n']}")
    for metric in ("availability", "lost_sales_rate"):
        f_, p_ = med[("forecast", metric)], med[("policy", metric)]
        print(f"  policy / forecast (medians, {metric}): {s(p_ / f_, 2) if f_ else '—'}")
    sub("path 0: the forecast arms − the rule (from the printed values)")
    k0 = pt["0"]["runs"]
    for a in ("forecast_floor_ref", "forecast_ref"):
        part = []
        for metric, n in (("availability", 2), ("lost_sales_rate", 2), ("store_stock_end", 0), ("picking_cost_try", 0),
                          ("shipped_units", 0), ("days_to_sale", 1)):
            part.append(f"{metric} {signed(diff(k0['rule_ref']['metrics'][metric], k0[a]['metrics'][metric], n), n)}")
        print(f"  {a} − rule_ref: " + " · ".join(part))
    sub("on how many paths ahead (higher availability, lower loss / cost / stock ahead; from the printed values)")
    from warehouse_to_store.paths import COMPARISONS, HIGHER_BETTER

    decimals = {"availability": 2, "lost_sales_rate": 2, "picking_cost_try": 0, "store_stock_end": 0}
    for a, c in COMPARISONS:
        part = []
        for metric, higher in HIGHER_BETTER.items():
            n = decimals[metric]
            count = sum((shown(pt[p]["runs"][a]["metrics"][metric], n) > shown(pt[p]["runs"][c]["metrics"][metric], n))
                        if higher else
                        (shown(pt[p]["runs"][a]["metrics"][metric], n) < shown(pt[p]["runs"][c]["metrics"][metric], n))
                        for p in order_p)
            part.append(f"{metric} {count}/{len(order_p)}")
        print(f"  {a} > {c}: " + " · ".join(part))
    sub("LightGBM (path 0)")
    pr = v.forecast_parameters
    print(f"  trained once (up to the day before the game season's first launch, close to three years of history); "
          f"not retrained in season. Parameters: {s(pr['num_leaves'])} leaves, {s(pr['n_estimators'])} trees, "
          f"learning rate {s(pr['learning_rate'], 2)}, at least {s(pr['min_child_samples'])} samples per leaf; "
          f"objective Poisson")
    fs = v.forecast_summary
    print(f"  training: {s(fs['mondays'])} Mondays, {s(fs['rows'])} rows (physical pairs, at least one in-stock day in "
          f"the target week); validation the last {s(fs['validation_mondays'])} Mondays, {s(fs['validation_rows'])} "
          f"rows: target-week sales mean {s(fs['validation_mean_y'], 2)} units, forecast mean "
          f"{s(fs['validation_mean_prediction'], 2)}")
    eq = v.equality
    ph = eq["physical"]
    print(f"  decision-time equality: on {s(eq['physical_pairs'])} physical pairs "
          f"{s(sum(1 for x in ph.values() if x['equal_share'] == 1.0))} / {s(len(ph))} features identical on the "
          f"offline and the View path; the forecasts' mean absolute difference {s(eq['forecast']['mean_abs_diff'], 4)}")
    game_runs = v.game["runs"]
    for arm in arms:
        ex.append((f"paths.json path 0 {arm} = game.json", pt["0"]["runs"][arm]["key"] == game_runs[arm]["key"]))
    current = all(pt[p].get("code") == v.paths_code for p in order_p)
    print(f"  paths.json's code digest {'current' if current else 'stale (a file outside the measurement, e.g. game.py, changed since)'}; "
          f"{s(v.path_runs)} path runs in the cache with today's code, measured with today's measurement code")
    ex += [("the paths' runs in the cache (today's code, data, versions)", v.path_runs == len(order_p) * len(arms)),
           ("every path done", all(pt[p].get("done") for p in order_p)),
           ("the paths measured with today's measurement code",
            all(pt[p]["runs"][k]["measure_code"] == v.measure_code for p in order_p for k in arms))]


def _line_table(v, name: str, ex) -> None:
    li = L(v, name)
    print(f"  {name} [{_settings_text(R(v, name))}]")
    print(f"    {'line':<11}{'demand':>11}{'sales':>11}{'loss':>8}{'avail.':>8}{'stock end':>11}{'shipped':>12}")
    for ln in LINES:
        r = li[ln]
        print(f"    {ln:<11}{s(r['demand_units']):>11}{s(r['sales_units']):>11}{pct(r['lost_sales_rate'], 1):>8}"
              f"{pct(r['availability'], 1):>8}{s(r['store_stock_end']):>11}{s(r['shipped_units']):>12}")
    ex.append((f"line {name}: Σ demand = metric", abs(sum(r["demand_units"] for r in li.values()) - M(v, name)["demand_units"]) < 0.5))


def line_section(v, ex) -> None:
    sub("buy level (rule, reference point: the same pack rule, cap, floor; only the buy differs)")
    _line_table(v, "rule_a040_priority_cover", ex)
    _line_table(v, "rule_ref", ex)
    a, c = L(v, "rule_a040_priority_cover"), L(v, "rule_ref")
    print("  buy 40% → 100%, availability (points): " + " · ".join(
        f"{ln} {signed(diff(a[ln]['availability'], c[ln]['availability'], 1), 1)}" for ln in LINES))
    sub("demo rule arms: line availability (buy × cap)")
    for cap in ("unconstrained", "loose", "tight"):
        for buy in ("a040", "a070", "a100"):
            name = f"demo_rule_{buy}_{cap}"
            li = L(v, name)
            print(f"  {cap:<14}{buy}: " + " · ".join(f"{ln} {pct(li[ln]['availability'], 1)}" for ln in LINES))
        a, c = L(v, f"demo_rule_a040_{cap}"), L(v, f"demo_rule_a100_{cap}")
        print(f"  {cap:<14}40% → 100%: " + " · ".join(
            f"{ln} {signed(diff(a[ln]['availability'], c[ln]['availability'], 1), 1)}" for ln in LINES))
    sub("arms (path 0, reference point)")
    for name in ("lumoda_unconstrained", "lumoda_ref", "rule_horizon_28", "forecast_floor_ref", "forecast_ref",
                 "rule_simple_ref"):
        _line_table(v, name, ex)


CAP_POINTS = (("×0.4", 0.4, "rule_cap_x040"), ("×0.6 (tight)", 0.6, "demo_rule_a100_tight"),
              ("×1.0 (reference)", 1.0, "rule_ref"), ("×1.6 (loose)", 1.6, "demo_rule_a100_loose"),
              ("∞ (constrained, no cap)", math.inf, "rule_cap_inf"))


def cartons_section(v, ex) -> None:
    sub("carton definition (the published `pack` table; the same as the initial allocation)")
    for _, r in v.published.packs.iterrows():
        print(f"  {r['pack_id']} {r['size_set']}: {s(r['units'])} units (by size order {r['distribution']})")
    print("  loose share (what stays loose of the part of an arriving batch that can make full cartons): " + " · ".join(
        f"{ln} {y(constants.LOOSE_SHARE[ln], 0)}" for ln in LINES))
    sub("pack rule (rule arm, reference cap; dispatch loose units first, full cartons for the remaining need if the "
        "rule allows)")
    print(f"  {'rule':<11}{'shipped':>12}{'cartons':>9}{'carton units':>14}{'loose':>9}{'avail.':>8}{'loss':>8}"
          f"{'picking TRY':>13}{'TRY/unit':>9}{'size dev.':>11}{'stock end':>11}{'broken %':>10}{'to sale':>9}")
    for label, name in (("A", "rule_ref"), ("B", "rule_pack_B"), ("C", "rule_pack_C"), ("no cartons", "rule_pack_none")):
        o = M(v, name)
        unit = ratio(o["picking_cost_try"], o["shipped_units"])
        print(f"  {label:<11}{s(o['shipped_units']):>12}{s(o['carton_count']):>9}{s(o['carton_units']):>14}"
              f"{s(o['loose_units']):>9}{pct(o['availability'], 1):>8}{pct(o['lost_sales_rate'], 1):>8}"
              f"{s(o['picking_cost_try']):>13}{s(unit, 2):>9}{s(o['size_deviation'], 1):>11}"
              f"{s(o['store_stock_end']):>11}{pct(o['broken_pair_share_pct'], 1):>10}{s(o['days_to_sale'], 1):>9}")
    a, nc = M(v, "rule_ref"), M(v, "rule_pack_none")
    cap = v.cal["cap"]
    nw = int(a["week_count"])
    print(f"  no cartons − A: availability {signed(diff(a['availability'], nc['availability'], 1), 1)} points; "
          f"shipped {signed(diff(a['shipped_units'], nc['shipped_units']))} units")
    print(f"  loose picking cap {s(cap)} units/week × {s(nw)} weeks = {s(cap * nw)} units; carried without cartons "
          f"{s(nc['shipped_units'])} units")
    print(f"  B − C availability gap "
          f"{signed(diff(M(v, 'rule_pack_C')['availability'], M(v, 'rule_pack_B')['availability'], 2), 2)} points; "
          f"A − B {signed(diff(M(v, 'rule_pack_B')['availability'], a['availability'], 2), 2)} points")
    sub("cap sweep (rule arm; multiples of the reference cap)")
    print(f"  {'cap':<26}{'units/week':>11}{'avail.':>8}{'loss':>8}{'loose':>10}{'cartons':>9}{'fill mean':>10}"
          f"{'fill peak':>10}{'weeks at cap':>14}{'picking TRY':>13}{'stock end':>11}")
    points = []
    for label, mult, name in CAP_POINTS:
        o = M(v, name)
        t = "—" if math.isinf(mult) else s(math.floor(cap * mult))
        bound = round(o["cap_bound_weeks_pct"] * o["week_count"] / 100)
        print(f"  {label:<26}{t:>11}{pct(o['availability'], 2):>8}{pct(o['lost_sales_rate'], 1):>8}"
              f"{s(o['loose_units']):>10}{s(o['carton_count']):>9}{pct(o['loose_fill_mean'], 1):>10}"
              f"{pct(o['loose_fill_peak'], 1):>10}"
              f"{(s(bound) + '/' + s(o['week_count'])) if not math.isinf(mult) else '—':>14}"
              f"{s(o['picking_cost_try']):>13}{s(o['store_stock_end']):>11}")
        points.append((mult, o["availability"]))
        ref_settings = dict(R(v, "rule_ref")["settings"])
        settings = dict(R(v, name)["settings"])
        ex.append((f"cap sweep {name}: differs from the reference point only in the cap",
                   {**settings, "cap": None} == {**ref_settings, "cap": None}))
    un = M(v, "demo_rule_a100_unconstrained")
    print(f"  unconstrained (no cap, no carton requirement): availability {pct(un['availability'], 2)} · loose "
          f"{s(un['loose_units'])} · picking {try_(un['picking_cost_try'])} · fill mean (to the reference cap) "
          f"{pct(un['loose_fill_mean'], 1)} · stock end {s(un['store_stock_end'])}")
    mult = unbound_cap(points, un["availability"])
    print("  the cap at which the constraint stops binding (definition, spec §3.5): the smallest sweep point whose "
          "availability comes within 1 point of the unconstrained (from the printed values)")
    result = "none" if mult is None else ("∞" if math.isinf(mult) else f"×{s(mult, 1)} ({s(math.floor(cap * mult))} units/week)")
    print(f"  result: {result}")
    for label, _, name in CAP_POINTS:
        print(f"    {label}: {signed(diff(un['availability'], M(v, name)['availability'], 2), 2)} points from the "
              f"unconstrained")


def priority_section(v, ex) -> None:
    print("The allocation priority sets the order in both stages (loose and cartons): cover (the store whose goods "
          "after dispatch")
    print("last the shortest time first), need (the largest need first), equal (the store that received least that "
          "week first).")
    groups = {"100%": {"cover": "rule_ref", "need": "rule_priority_need", "equal": "rule_priority_equal"},
              "40%": {o: f"rule_a040_priority_{o}" for o in ("cover", "need", "equal")}}
    for buy, arms in groups.items():
        sub(f"buy {buy}")
        print(f"  {'priority':<10}{'avail.':>8}{'loss':>8}{'size dev.':>11}{'stock end':>11}{'broken %':>10}"
              f"{'DC-empty loss':>15}{'to sale':>9}")
        av = []
        for o_, name in arms.items():
            o = M(v, name)
            av.append(o["availability"])
            print(f"  {o_:<10}{pct(o['availability'], 2):>8}{pct(o['lost_sales_rate'], 2):>8}{s(o['size_deviation'], 1):>11}"
                  f"{s(o['store_stock_end']):>11}{pct(o['broken_pair_share_pct'], 1):>10}"
                  f"{pct(o['dc_empty_loss_share_pct'], 1):>15}{s(o['days_to_sale'], 1):>9}")
        print(f"  range (highest − lowest availability): {s(diff(min(av), max(av), 2), 2)} points")
    sc = v.game["scarcity"]
    sub("scarcity decision")
    for a in ("a100", "a040"):
        d = sc[a]
        print(f"  buy {s(int(a[1:]))}%: share of the request cut by the DC stock in the unconstrained arm "
              f"{pct(d['unconstrained_cut_share_pct'], 1)}; DC-empty loss share in the unconstrained arm "
              f"{pct(d['unconstrained_dc_empty_loss_share_pct'], 1)}")
    print(f"  binding (the range between priorities at buy 40% ≥ {s(sc['threshold_pts'], 1)} points): "
          f"{'yes' if sc['binding'] else 'no'}; the scarcer buy (20%) {'not run' if sc['binding'] else 'run'}")
    o = M(v, "rule_ref")
    bound = round(o["cap_bound_weeks_pct"] * o["week_count"] / 100)
    print(f"  weeks the loose picking cap filled at the reference point: {s(bound)} / {s(o['week_count'])}; fill mean "
          f"{pct(o['loose_fill_mean'], 1)}")
    ex.append(("the scarcity decision = the measurement in game.json", abs(sc["a040"]["range"] - (max(
        M(v, f"rule_a040_priority_{x}")["availability"] for x in ("cover", "need", "equal")) - min(
        M(v, f"rule_a040_priority_{x}")["availability"] for x in ("cover", "need", "equal")))) < 1e-9))


def _target_summary(h: report_b.TargetResult) -> dict:
    n = len(h.monday) - 1          # the last Monday's target week runs past the window
    sl = slice(0, n)
    return {"n": n, **{a: float(getattr(h, a)[sl].sum()) for a in
                       ("forecast", "forecast_raw", "ss_total", "target", "target_raw", "total", "demand")},
            "binding": float(h.binding[sl].mean()), "binding_zero": float(h.binding_zero[sl].mean()),
            "on_sale": float(h.on_sale[sl].mean())}


def rule_target_section(v, ex) -> None:
    print("Target = max(forecast, safety stock); forecast = the last 7 days' sales ÷ in-stock days × 7 × the week "
          "factor.")
    print("The pair-level target is not in the arm's log: it is rebuilt from the run's own tables (report_b note);")
    print("the physical pairs on sale (the option on sale, the store open). True demand: the target week (the next "
          "day + 7 days),")
    print("physical stores; the first 17 Mondays, as the last Monday's target week runs past the window.")
    for name, h in v.target.items():
        z = _target_summary(h)
        sub(f"{name} ({floor_text(h.safety_stock)})")
        print(f"  {s(z['n'])} Mondays: Σ forecast {s(z['forecast'])} · Σ safety stock {s(z['ss_total'])} · Σ target "
              f"{s(z['target'])} · Σ true demand {s(z['demand'])}")
        print(f"  target stock / the target week's true demand {y(ratio(z['target'], z['demand']))} · forecast / true "
              f"demand {y(ratio(z['forecast'], z['demand']))}")
        print(f"  pairs the floor binds (safety stock > forecast): mean per Monday {s(z['binding'])} / "
              f"{s(z['on_sale'])} pairs on sale ({y(ratio(z['binding'], z['on_sale']))}); of these with a forecast of "
              f"0 {s(z['binding_zero'])} ({y(ratio(z['binding_zero'], z['binding']))})")
        print(f"  sum against max: Σ (forecast + safety stock) {s(z['total'])}; its ratio to max "
              f"{y(ratio(z['total'], z['target']))}, i.e. the sum target is {pct(100 * (ratio(z['total'], z['target']) - 1), 1)} "
              f"above max ({signed(diff(z['target'], z['total']))} units; the target only, the outcome effect not measured)")
        same = int(np.sum(np.isclose(h.new_target, h.logged_target, rtol=1e-9, atol=1e-6)))
        r = np.abs(h.new_target / h.logged_target - 1)
        i = int(np.argmax(r))
        print(f"  rebuild check: Mondays identical to the log {s(same)} / {s(len(r))}; largest gap Monday "
              f"{report_b._ts(h.monday[i]).date()} {pct(100 * r[i], 2)}")
        ex += target_checks(h)
    ref = v.target["rule_ref"]
    sub("rule_ref, per Monday (pairs on sale)")
    print(f"  {'#':>3} {'date':<11}{'on sale':>10}{'forecast':>10}{'target':>10}{'demand':>10}{'binding':>10}")
    for i, p in enumerate(ref.monday):
        inside = min(7, (pd.Timestamp(constants.GAME_END) - report_b._ts(p)).days)
        note = "" if inside >= 7 else f"  (partial: {s(inside)} days of the target week in the window; not in the totals)"
        print(f"  {i + 1:>3} {str(report_b._ts(p).date()):<11}{s(ref.on_sale[i]):>10}{s(ref.forecast[i]):>10}"
              f"{s(ref.target[i]):>10}{s(ref.demand[i]):>10}{s(ref.binding[i]):>10}{note}")
    fm = v.first
    sub("first Monday: the rule's and LightGBM's forecast (every arm's history the same; pairs on sale)")
    print(f"  pairs on sale {s(fm.on_sale)} · true demand (target week) {s(fm.demand)}")
    r = ratio(fm.lgbm_forecast, fm.rule_forecast)
    print(f"  forecast: rule {s(fm.rule_forecast)} · LightGBM {s(fm.lgbm_forecast)} (LightGBM / rule {s(r, 3)}: "
          f"LightGBM {pct(100 * (r - 1), 1)} above the rule)")
    print(f"  target: rule (max(forecast, floor)) {s(fm.rule_target)} · LightGBM + floor {s(fm.floor_target)} · "
          f"LightGBM only {s(fm.lgbm_forecast)}; rule / LightGBM only {s(ratio(fm.rule_target, fm.lgbm_forecast), 2)} "
          f"times")
    print(f"  forecast / true demand: rule {y(ratio(fm.rule_forecast, fm.demand))} · LightGBM "
          f"{y(ratio(fm.lgbm_forecast, fm.demand))}")
    ex += [("first Monday LightGBM (physical) = the forecast_ref log", abs(fm.lgbm_physical / fm.logged_forecast - 1) < 1e-6),
           ("first Monday max(LightGBM, floor) (physical) = the forecast_floor_ref log",
            abs(fm.floor_physical / fm.logged_floor - 1) < 1e-6)]


def censoring_section(v, ex) -> None:
    print("Censoring correction: rate = sales ÷ in-stock days (not calendar days). The outcome effect (a rule run "
          "without the correction)")
    print("is NOT in the grid: not measured; the article cannot use v2's availability gap. Its effect at target "
          "level is computed")
    print("with the same run's history (rule_ref; pairs on sale, the first 17 Mondays).")
    z = _target_summary(v.target["rule_ref"])
    print(f"  Σ forecast: uncorrected {s(z['forecast_raw'])} → corrected {s(z['forecast'])} "
          f"({pct(100 * (ratio(z['forecast'], z['forecast_raw']) - 1), 1)})")
    print(f"  Σ target:   uncorrected {s(z['target_raw'])} → corrected {s(z['target'])} "
          f"({pct(100 * (ratio(z['target'], z['target_raw']) - 1), 1)})")
    sub("the story's empty-shelf example (published world, the scene's SKU, window)")
    ce = v.story["censoring"]
    print(f"  {ce['name']} ({ce['sku']}): {s(ce['calendar_days'])} calendar days, {s(ce['in_stock_days'])} in-stock "
          f"days, sales {s(ce['sales'])}")
    print(f"  rate: per calendar day {s(ce['rate_calendar'], 2)} · per in-stock day {s(ce['rate_in_stock'], 2)} "
          f"({s(ratio(ce['rate_in_stock'], ce['rate_calendar'], 2, 2), 1)} times)")
    ex.append(("empty-shelf example: sales = sales on in-stock days", ce["sales"] == ce["sales_in_stock"]))


def simple_section(v, ex) -> None:
    print("rule_simple: instead of the rule's forecast the shared package's decision-time Simple (the Lost Sales "
          "series' estimator;")
    print("the raw 7 days × the week factor); floor, pack rule, cap the same. Path 0 only.")
    a, c = M(v, "rule_ref"), M(v, "rule_simple_ref")
    for metric, n in (("availability", 2), ("lost_sales_rate", 2), ("permanent_loss_rate", 2), ("store_stock_end", 0),
                      ("picking_cost_try", 0), ("days_to_sale", 1), ("broken_pair_share_pct", 1), ("shipped_units", 0)):
        print(f"  {metric:<22} rule {b(metric, a[metric]):>14} · Simple {b(metric, c[metric]):>14} · gap "
              f"{signed(diff(a[metric], c[metric], n), n)}")


def story_section(v, ex) -> None:
    st = v.story
    sc = st["scene"]
    print(f"Scene (published world, Lumoda's unconstrained rule; the choice ladder R32): {sc['model_name']} "
          f"{sc['colour']} {sc['size']} ({sc['sku']}, {sc['line']}, {sc['size_set']})")
    print(f"  the game's Monday {s(sc['monday_number'])} ({sc['monday']}), {s(sc['days_since_launch'])} days after "
          f"launch; rate window {s(sc['rate_window_days'])} days before / after")
    print(f"  request {s(sc['request_total'])} units ({s(sc['n_request_stores'])} stores: Ali {s(sc['n_ali_request'])}, "
          f"Veli {s(sc['n_veli_request'])}); shipped {s(sc['shipped_total'])} units")
    d = v.published.story_dc
    print(f"  DC stock (published `dc_stock`, morning snapshot): that Monday {sc['sku']} {s(d['monday']['sku'])} units "
          f"(every size of the option {s(d['monday']['option'])}); the next morning {s(d['next_day']['sku'])} units")
    print("  replenishment leaving the DC that Monday: " + ", ".join(f"{m} {s(a)} units" for m, a in d["shipped"].items()))
    sub("stores (request, shipped; in-stock-day rate = sales ÷ in-stock days, before / after)")
    print(f"  {'store':<14}{'person':<7}{'req.':>6}{'sent':>6}   {'before days / sales / rate':<28}"
          f"{'after days / sales / rate':<28}")
    for m in sc["stores"]:
        be, af = m["before"], m["after"]
        print(f"  {m['name']:<14}{m['person']:<7}{s(m['request']):>6}{s(m['shipped']):>6}   "
              f"{s(be['in_stock_days']) + ' / ' + s(be['sales']) + ' / ' + s(be['rate'], 2):<28}"
              f"{s(af['in_stock_days']) + ' / ' + s(af['sales']) + ' / ' + s(af['rate'], 2):<28}")
    g = sc["groups"]
    for name, label in (("ali_not_shipped", "Ali's stores that received nothing"),
                        ("veli_shipped", "Veli's store that received goods")):
        x = g[name]
        print(f"  {label} ({', '.join(x['stores'])}): before {s(x['before']['rate'], 2)} · after {s(x['rate'], 2)} "
              f"units/in-stock day")
    ev = sc["evidence"]
    print(f"  evidence (group rate gap, z): before {s(ev['z_before'], 2)} · after {s(ev['z_after'], 2)}")
    sub("check by store (is every Ali store that received nothing faster than every Veli store that received goods)")
    stores = {m["store_id"]: m for m in sc["stores"]}
    ali = [stores[m] for m in g["ali_not_shipped"]["stores"]]
    veli = [stores[m] for m in g["veli_shipped"]["stores"]]
    for period in ("before", "after"):
        slowest_ali = min(shown(m[period]["rate"], 2) for m in ali)
        fastest_veli = max(shown(m[period]["rate"], 2) for m in veli)
        print(f"  {period}: the slowest Ali store without goods {s(slowest_ali, 2)} > the fastest Veli store with goods "
              f"{s(fastest_veli, 2)}: {'holds' if slowest_ali > fastest_veli else 'fails'}")
    rm = sc["rule_metrics"]
    print(f"  product-wide (report column, not on the ladder; R32): over the whole window on this option the "
          f"unconstrained rule {pct(rm['availability_rule'], 2)}, Lumoda {pct(rm['availability_lumoda'], 2)} "
          f"availability; loss {pct(rm['lost_sales_rate_rule'], 2)} / {pct(rm['lost_sales_rate_lumoda'], 2)}")
    sub("the choice ladder")
    print("  " + " → ".join(f"{a} {s(n)}" for a, n in st["ladder"]["funnel"]))
    print(f"  candidates meeting every criterion {s(st['ladder']['report']['full_match'])}; of these, where the rule "
          f"is better product-wide {s(st['ladder']['report']['full_match_rule_better'])}")
    al = st["alternative"]
    print(f"  alternative: {al['model_name']} {al['colour']} {al['size']} ({al['sku']}), the game's Monday "
          f"{s(al['monday_number'])}; request {s(al['request_total'])}, shipped {s(al['shipped_total'])}")
    ex += [("story: the stores' requests total = the scene's request",
            sum(m["request"] for m in sc["stores"]) == sc["request_total"]),
           ("story: the shipments to the stores total = the scene's shipped",
            sum(m["shipped"] for m in sc["stores"]) == sc["shipped_total"]),
           ("story: the published shipments = the scene's shipped (per store)",
            d["shipped"] == {m["store_id"]: m["shipped"] for m in sc["stores"] if m["shipped"]}),
           ("the story runs are the measured records in game.json",
            all(v.game["runs"][x["name"]]["key"] == x["key"] for x in st["source"]["runs"].values()))]


def demo_section(v, ex) -> None:
    import scenarios

    print("Dial: the DC buy × the need calculation × the loose picking cap (27 combinations; path 0, the demo block, "
          "from the cache only).")
    print("Values with the same rounding as the site's file (percentages and days to one decimal, units and TRY "
          "whole numbers).")
    res = v.demo["results"]
    measures = list(scenarios.SUMMARY_METRICS)
    print(f"  {'combination':<34}" + "".join(f"{o:>22}" for o in measures))
    for key, g in res.items():
        print(f"  {key:<34}" + "".join(
            f"{s(g['summary'][o], scenarios.SUMMARY_METRICS[o][1]):>22}" for o in measures))
    sub("the dial's differences (availability, points; from the printed one-decimal values)")
    av = {k: g["summary"]["availability"] for k, g in res.items()}
    for buy in scenarios.BUY_LEVELS:
        for method in scenarios.METHODS:
            k = lambda t: av[scenarios.key(buy, method, t)]  # noqa: E731
            print(f"  {buy}% {method:<15} cap: tight → loose {signed(diff(k('tight'), k('loose'), 1), 1)} · loose → "
                  f"unconstrained {signed(diff(k('loose'), k('unconstrained'), 1), 1)} · tight → unconstrained "
                  f"{signed(diff(k('tight'), k('unconstrained'), 1), 1)}")
    for buy in scenarios.BUY_LEVELS:
        for cap in scenarios.CAPS:
            d = {m: av[scenarios.key(buy, m, cap)] for m in scenarios.METHODS}
            print(f"  {buy}% {cap:<14} method: rule − LightGBM + floor {signed(diff(d['forecast_floor'], d['rule'], 1), 1)} · "
                  f"rule − LightGBM only {signed(diff(d['forecast'], d['rule'], 1), 1)} · range (highest − lowest) "
                  f"{s(diff(min(d.values()), max(d.values()), 1), 1)}")
    for method in scenarios.METHODS:
        for cap in scenarios.CAPS:
            print(f"  {method:<15} {cap:<14} buy 40% → 100%: "
                  f"{signed(diff(av[scenarios.key(40, method, cap)], av[scenarios.key(100, method, cap)], 1), 1)}")
    import json as _json

    target = scenarios.TARGET
    file = _json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    ex += [("demo: 27 combinations", len(res) == 27),
           ("demo: the site's file = the report's combinations", file.get("results") == res and
            file.get("parameters") == v.demo["parameters"])]


def narrative_section(v, ex) -> None:
    print("Values set for the narrative, not from the data (assumptions; the articles do not present them as exact "
          "numbers):")
    print("  loose share (the part of an arriving batch that stays loose): " + " · ".join(
        f"{ln} {y(p, 0)}" for ln, p in constants.LOOSE_SHARE.items()))
    print(f"  picking cost: TRY {s(constants.LOOSE_TRY_PER_UNIT)} per loose unit, TRY {s(constants.CARTON_TRY)} per "
          f"carton")
    print(f"  cap ratio: the weekly loose picking cap = Lumoda's weekly mean replenishment units in the calibration "
          f"window × {s(constants.CAP_RATIO, 2)}")
    for key, value in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {key}: {value} (article 1's scene)")
    if v is not None:
        o = M(v, "rule_ref")
        sub("sensitivity to the loose unit cost (rule_ref; loose and carton counts the same, the loose TRY/unit varies)")
        for t in (5, 10, 20):
            print(f"  loose TRY {s(t)}/unit: picking {try_(o['loose_units'] * t + o['carton_count'] * constants.CARTON_TRY)}")
        ex.append(("picking cost = loose × 10 + cartons × 20 (rule_ref)",
                   abs(o["loose_units"] * constants.LOOSE_TRY_PER_UNIT + o["carton_count"] * constants.CARTON_TRY
                       - o["picking_cost_try"]) < 0.5))


def conservation_section(v, ex) -> None:
    ex.append(("the runs were opened from the cache (the engine did not run)", len(v.opened) > 0))
    n = conservation(ex)
    print(f"  {s(n)} checks held: sales ≤ demand, the arm's log = shipments, FIFO, measurement code, paths = game, "
          "diagnosis totals,")
    print("  contributions = gap, broken table = metric, line totals, rebuilt target = log, first-Monday LightGBM = log,")
    print("  cap sweep, reference cap, recall, story (request, dispatch, run keys), demo file, picking cost.")
    print(f"  run cache: {s(len(v.opened))} runs opened from the cache (today's code, v4 file and versions; the engine "
          "did not run)")


SECTIONS = [
    ("DATA", data_section), ("DC", dc_section), ("CALIBRATION", calibration_section), ("PATH 0", path0_section),
    ("LUMODA AND THE RULE", lumoda_section), ("PATHS", paths_section), ("LINE BREAKDOWN", line_section),
    ("CARTONS AND CAP", cartons_section), ("PRIORITY", priority_section), ("RULE TARGET", rule_target_section),
    ("CENSORING", censoring_section), ("SIMPLE", simple_section), ("STORY", story_section), ("DEMO", demo_section),
    ("NARRATIVE ASSUMPTIONS", narrative_section), ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; conservation last (if it fails, AssertionError)."""
    print("Warehouse to store (replenishment) — the v4 report. Sources: the game runs (output/runs, output/game.json), "
          "the paths (output/paths.json), calibration, story, the published v4 tables.")
    ex: list = []
    for name, f in SECTIONS:
        heading(name)
        f(v, ex)
    conservation(ex)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0]).parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            v = report_b.prepare()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    code, text = buffered(lambda: body(v))
    if code:
        return code
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
