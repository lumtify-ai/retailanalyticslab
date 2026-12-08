"""EVERY published number of the Route Optimisation series (6 articles) is printed from here.

    cd cases\\route-optimisation
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m route_optimisation.runner calibrate headline all157 curve exact measure
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt

Under rule B (CLAUDE.md "Source of truth") the articles' numbers come from the Turkish edition's full run
(`cikti/rapor.txt`); this report is the same code in English, kept so the English edition can print its own
report from its own run if the owner decides to make one (full runs cost hours).

Standing rule: a new number goes in here before it enters an article; the number check (`python
number_check.py`) checks that every number of the articles appears in the report. Numbers are printed in English
(comma thousands, point decimals, `1.23%`, `−0.32`). The articles write the path median; the path-0 number is
labelled "in the published data". Money is in TRY m (two decimals; beside it one decimal), TRY per Monday whole.

The input is `output/run.json` only (`runner.block_measure`); this file reads no data and runs no arm. The report
is written to a buffer first; if `run.json` is missing, if its keys (arm code, measurement code, runner code,
calibration code, the layer's meta.json) differ from today's, or if conservation fails, not a single line goes
to stdout, the message goes to stderr, exit code 1.

Sections (`SECTIONS`, in this order): DISCOVERY, LUMODA, COST, PARAMETERS, CALIBRATION, MAIN TABLE, PATHS,
HEADLINE, YEARS, COST LINES, K1, K2, K3, K4, K5, BINDING DIMENSION, CURVE, DISTANCE TO OPTIMUM, SCENE, DEMO,
157 DAYS, LIMITS, CONSERVATION.

Definitions (Global Constraints, spec §4.2):
- **Late count**: routed deliveries with (a share with) `window_breach ∨ day_slip` ∪ the deliveries Lumoda
  routes but the arm pushes to part load; the sum over the headline days.
- **Condition**: an arm passes if on each of the five paths its late count does not exceed Lumoda's on the same
  path.
- **Gap**: the arm's TRY minus Lumoda's TRY on the same path; matched per path, then the median is taken.
- **Invalid**: an arm with a capacity or driver breach on a path; it does not enter the headline, it is written
  on the INVALID line.
- **Headline**: the gap of the valid arm (K1–K5) passing the condition with the smallest gap. If K5 does not
  pass, on which path and by how many lates K5 exceeded is written. No TRY price is put on lateness.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from route_optimisation import constants as c
from route_optimisation import measure, ordering, runner

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "output" / "run.json"
ARMS = c.ARM_ORDER
ARM_NAMES = {"K0": "K0 Lumoda", "K1": "K1 Sequence", "K2": "K2 Window", "K3": "K3 Consolidation",
             "K4": "K4 Vehicle", "K5": "K5 Combined"}
_TOL = 1e-6


class Missing(Exception):
    """An input the report rests on is missing or old (stderr, exit 1)."""


# ---------------------------------------------------------------------------
# Format (the SKU rationalisation report's rules)
# ---------------------------------------------------------------------------


def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return text.lstrip("-").replace(".", "").replace(",", "").strip("0") == ""


def rnd(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints (half up, in decimal arithmetic)."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    if isinstance(x, int) and not isinstance(x, bool) and decimals == 0:
        text = f"{x:,}"
    else:
        text = f"{rnd(x, decimals):,.{decimals}f}"
    if _is_zero(text):
        text = text.lstrip("-")
    return text.replace("-", "−")


def pct(x, decimals: int = 2) -> str:
    """A percentage, x already a percentage: 1.234 → 1.23%; negative → −3.20%."""
    if _none(x):
        return "—"
    body = s(abs(float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def signed(x, decimals: int = 0) -> str:
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def mtry(x) -> str:
    """TRY m, two decimals and one decimal: "78.67 (78.7)"."""
    return f"{s(x / 1e6, 2)} ({s(x / 1e6, 1)})"


def mtry_gap(x) -> str:
    return f"{signed(x / 1e6, 2)} TRY m ({signed(x / 1e6, 1)})"


def percent(x) -> str:
    return f"{pct(x, 2)} ({pct(x, 1)})"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def table(headers: list[str], rows: list[list[str]]) -> None:
    width = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    print("  " + "  ".join(h.ljust(w) for h, w in zip(headers, width)))
    for r in rows:
        print("  " + "  ".join(x.ljust(w) for x, w in zip(r, width)))


def date(day_id: str) -> str:
    """`YYYYMMDD` → `YYYY-MM-DD`."""
    return f"{day_id[:4]}-{day_id[4:6]}-{day_id[6:]}"


def conservation(checks: list[tuple[str, bool]]) -> int:
    if not checks:
        raise AssertionError("conservation: no check at all")
    errors = [name for name, ok in checks if not bool(ok)]
    if errors:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(errors))
    return len(checks)


def buffered(body) -> tuple[int, str]:
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


# ---------------------------------------------------------------------------
# Calculations (from run.json only)
# ---------------------------------------------------------------------------


def paths(d: dict) -> dict[int, dict]:
    return {int(y): v for y, v in sorted(d.items(), key=lambda x: int(x[0]))}


def med(o: dict[int, dict], field: str) -> float:
    x = [float(v[field]) for v in o.values() if not _none(v[field])]
    return statistics.median(x) if x else float("nan")


def gaps(o: dict[int, dict], lum: dict[int, dict], field: str = "cost_try") -> dict[int, float]:
    """The matched gap per path: arm − Lumoda, on the same path."""
    if set(o) != set(lum):
        raise Missing(f"paths differ: {sorted(o)} ↔ {sorted(lum)}")
    return {y: float(o[y][field]) - float(lum[y][field]) for y in o}


def gap_median(o, lum, field: str = "cost_try") -> float:
    return statistics.median(gaps(o, lum, field).values())


def gap_pct(o, lum, field: str = "cost_try") -> float:
    """The median of (arm − Lumoda) ÷ Lumoda × 100 per path."""
    f = gaps(o, lum, field)
    return statistics.median(f[y] / float(lum[y][field]) * 100 for y in f)


def condition(o: dict[int, dict], lum: dict[int, dict]) -> measure.Condition:
    k = pd.DataFrame({"late": {y: v["late"] for y, v in o.items()}}).rename_axis("path")
    lm = pd.DataFrame({"late": {y: v["late"] for y, v in lum.items()}}).rename_axis("path")
    return measure.condition(k, lm)


def breaches(o: dict[int, dict]) -> dict[int, tuple[int, int]]:
    """Path → (capacity, driver) breaches; only the paths with breaches."""
    return {y: (int(v["capacity_breaches"]), int(v["driver_breaches"])) for y, v in o.items()
            if v["capacity_breaches"] or v["driver_breaches"]}


class Data:
    def __init__(self, k: dict):
        self.k = k
        self.headline = {name: paths(k["headline"][name]) for name in ARMS}
        self.all = {name: paths(k["all157"][name]) for name in ARMS}
        self.curve = {int(g): paths(x) for g, x in k["curve"].items()}
        self.lum = self.headline["K0"]
        self.days = {name: len(x) for name, x in k["days"].items()}
        self.margin = {name: int(k["settings"][name]["margin_min"]) for name in ARMS}
        self.year = {year: {**x, "arms": {name: paths(o) for name, o in x["arms"].items()}}
                     for year, x in sorted(k["years"].items())}

    def invalid(self) -> dict[str, dict[int, tuple[int, int]]]:
        return {name: breaches(o) for name, o in self.headline.items() if breaches(o)}

    def headline_arm(self) -> tuple[str | None, list[str]]:
        """(the headline arm, the valid arms passing the condition, ordered by gap)."""
        invalid = self.invalid()
        passing = [name for name in ARMS[1:] if name not in invalid and condition(self.headline[name], self.lum).passed]
        passing.sort(key=lambda name: (gap_median(self.headline[name], self.lum), ARMS.index(name)))
        return (passing[0] if passing else None), passing


def read(path: Path) -> dict:
    if not path.exists():
        raise Missing(f"{path} missing; first: python -m route_optimisation.runner calibrate headline all157 curve "
                      "exact measure")
    k = json.loads(path.read_text(encoding="utf-8"))
    today = runner.keys()
    old = [name for name, x in today.items() if k.get("keys", {}).get(name) != x]
    if old:
        raise Missing(f"{path} is old: {', '.join(old)} differ from today's; run `python -m "
                      "route_optimisation.runner measure` again (the earlier blocks if the plans changed)")
    return k


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def discovery(v: Data) -> None:
    heading("DISCOVERY")
    g = v.days
    print(f"  Mondays: calibration {g['calibration']} (2023, path 0 only), headline {g['headline']} (2024–2025, "
          f"paths 0–4), in all {g['all']}")
    print("  scope: Monday deliveries only, the source only the DC (Gebze); outside Mondays Lumoda's rule stays")
    o = v.lum[0]
    print(f"  Lumoda in the headline (path 0): routed deliveries (the denominator) {s(int(o['deliveries']))}, part-load "
          f"deliveries {s(int(o['part_load_deliveries']))}, trips {s(int(o['trips']))}, hired trips "
          f"{s(int(o['hired_trips']))}")
    print(f"  stops per trip {s(o['stop_rows'] / o['trips'], 2)}; trips with 2+ stops {s(int(o['trips_2_stops']))} "
          f"({pct(o['trips_2_stops'] / o['trips'] * 100, 1)}), with 3+ stops {s(int(o['trips_3_stops']))} "
          f"({pct(o['trips_3_stops'] / o['trips'] * 100, 1)})")
    print(f"  part load's share of the TRY (path 0) {percent(o['cost_part_load_try'] / o['cost_try'] * 100)}; volume "
          f"fill {pct(o['volume_fill'] * 100, 1)}, in own vehicles {pct(o['volume_fill_own'] * 100, 1)}")


def _lumoda_row(label: str, o: dict, days: int) -> list[str]:
    return [label, mtry(o["cost_try"]), mtry(o["cost_routed_try"]), mtry(o["cost_part_load_try"]), s(int(o["trips"])),
            s(int(o["hired_trips"])), s(o["km"], 0), s(int(o["late"])), pct(o["on_time_share"] * 100, 2),
            s(int(o["deliveries"])), s(o["cost_try"] / days, 0)]


def _median_summary(o: dict[int, dict]) -> dict:
    return {a: med(o, a) for a in o[0]}


def lumoda(v: Data) -> None:
    heading("LUMODA")
    print("  K0 = Lumoda's published plan (lumoda_route). TRY in TRY m; late = window breach ∪ day slip; the on-time "
          "share is over routed deliveries, the denominator beside it")
    cal = v.k["calibration_path0"]["K0"]
    rows = [_lumoda_row("calibration, path 0", cal, v.days["calibration"]),
            _lumoda_row("headline, path 0 (published)", v.lum[0], v.days["headline"]),
            _lumoda_row("headline, path median", _median_summary(v.lum), v.days["headline"]),
            _lumoda_row("157 days, path 0", v.all["K0"][0], v.days["all"]),
            _lumoda_row("157 days, path median", _median_summary(v.all["K0"]), v.days["all"])]
    table(["set", "TRY", "routed", "part load", "trips", "hired", "km", "late", "on time", "denominator",
           "TRY/Monday"], rows)
    print("  headline paths (late):", ", ".join(f"path {y} {s(int(o['late']))}" for y, o in v.lum.items()))


def cost(v: Data) -> None:
    """Article 2 (R42): the tariff, Lumoda's lines, the lines of the driver hours, the rule as measured, the
    windows."""
    heading("COST")
    m = v.k["costs"]
    print("  tariff (published vehicle_type; own vehicles: fleet, ownership own):")
    table(["type", "pallets", "trip charge TRY", "km TRY", "driver hour TRY", "own vehicles"],
          [[t, s(x["pallets"], 0), s(x["cost_per_trip_try"], 0), s(x["cost_per_km_try"], 1),
            s(x["driver_cost_per_hour_try"], 0), s(int(x["own_vehicles"]))] for t, x in m["tariff"].items()])
    print(f"  in a hired vehicle the trip charge × {s(m['hire_premium'], 2)} (the hire premium); a trip's TRY = trip "
          "charge + km × km TRY + duration (hours) × driver hour TRY; part load per pallet, by km band (the tariff in "
          "SCENE)")
    lum, o0 = v.lum, v.lum[0]
    print(f"  Lumoda's lines (headline, {v.days['headline']} Mondays); the share against path 0's total:")
    rows = []
    for field, label in (("cost_trip_charge_try", "trip charge (hire premium included)"),
                         ("cost_hire_premium_try", "hire premium"), ("cost_km_try", "km"),
                         ("cost_driver_try", "driver hours"), ("cost_routed_try", "routed"),
                         ("cost_part_load_try", "part load"), ("cost_try", "total")):
        rows.append([label, mtry(o0[field]), pct(o0[field] / o0["cost_try"] * 100, 1), mtry(med(lum, field)),
                     s(o0[field] / v.days["headline"], 0)])
    table(["line", "path 0 (TRY m)", "path 0 share", "path median (TRY m)", "TRY per Monday (path 0)"], rows)
    same, changing = [], []
    for field, label in (("cost_trip_charge_try", "trip charge"), ("cost_km_try", "km"),
                         ("cost_part_load_try", "part load"), ("cost_driver_try", "driver hours"),
                         ("cost_try", "total")):
        x = [o[field] for o in lum.values()]
        if max(x) - min(x) <= _TOL * max(1.0, abs(max(x))):
            same.append(label)
        else:
            changing.append(f"{label} {s(min(x) / 1e6, 2)}–{s(max(x) / 1e6, 2)} TRY m")
    g = [int(o["late"]) for o in lum.values()]
    same_text = (", ".join(same[:-1]) + " and " + same[-1]) if len(same) > 1 else (same[0] if same else "—")
    print(f"  across the paths (Lumoda): {same_text} the same on every path; changing: "
          f"{'; '.join(changing) if changing else '—'}; late {s(min(g))}–{s(max(g))}")
    du = m["duration_h"]
    lines = ", ".join(f"{name} {s(du[k], 0)} ({pct(du[k] / du['total'] * 100, 1)})" for k, name in
                      (("driving", "driving"), ("break", "breaks"), ("rest", "rest"), ("wait", "waiting"),
                       ("unload", "unloading")))
    print(f"  driver hours: from departure to the return to the DC; in the published data (path 0) "
          f"{s(du['total'], 0)} hours: {lines}; trips with a rest {s(int(m['rested_trips']))} / {s(int(m['trips']))}")
    k = m["rule"]
    print(f"  Lumoda's rule, measured in the headline plan: trips per city (SCENE: trips calling at more than one "
          f"city); stops in store-number order on {s(int(k['sequence_ascending']))} / {s(int(k['trips']))} trips; the "
          f"planned arrival at the first stop is {clock(k['first_arrival_min'])} on the target day (the departure is "
          f"rounded down, at most 1 min early) on {s(int(k['first_arrival_by_rule']))} / {s(int(k['trips']))}; the "
          f"delivery window is not looked at: in the planned schedule (every multiplier 1) deliveries missing their "
          f"window {s(int(k['plan_late_deliveries']))} ({s(int(k['plan_late_trips']))} trips); part-load threshold "
          f"{s(m['part_load_threshold_km'], 0)} km")
    print("  on time (the measurement engine): the handover is the moment unloading starts; a vehicle arriving before "
          "the window opens waits until it opens (waiting is not late; it enters the duration and the driver hours); "
          "a handover after the window closes is a window breach, on a day after the target day a day slip; both are "
          "late (the engine's rota.rota_olc_cekirdek; measure.late_sets)")
    print("  paths: the plans are built with planned durations without multipliers (the planned schedule); the "
          "measurement engine turns the plan into actual durations with the hidden truth (the path's traffic, the "
          "unloading time at the store); the luck of traffic and unloading is drawn five times (paths 0–4); path 0 is "
          "the published world (CONSERVATION: K0's path-0 trips equal the published table); the headline is the "
          "median of the five paths (the engine's olc.yollarda_olc; measure.on_paths)")
    w = m["window"]
    print(f"  windows (store_receiving): {s(int(w['stores']))} stores; opening {clock(w['opening_min'][0])}–"
          f"{clock(w['opening_min'][1])}; closing {clock(w['closing_min'][0])}–{clock(w['closing_min'][1])}; length "
          f"shortest {s(w['length_min'][0], 0)} min, median {s(w['length_min'][1], 0)} min, longest "
          f"{s(w['length_min'][2], 0)} min")


PARAMETER_NOTES = {
    "GRID_MARGIN_MIN": "safety-margin grid (min; calibration and curve)",
    "GRID_DRIVING_MARGIN": "driving-margin grid (R30: one value)",
    "GRID_SAVINGS_LAMBDA": "savings λ grid (R30: one value)",
    "MARGIN_MIN": "safety margin default (min)",
    "DRIVING_MARGIN": "driving margin default",
    "FULL_ENUMERATION_LIMIT": "the largest stop count for which every order within a trip is enumerated (above it 2-opt)",
    "SAVINGS_LAMBDA": "the weight of the a–b leg in the savings method",
    "LOCAL_ROUNDS": "the most rounds of the local search",
    "DEPARTURE_STEP_MIN": "the step of the latest-departure search (min)",
    "PULP_MIN_DELIVERIES": "the fewest own-vehicle deliveries in an exact-model sample",
    "PULP_MAX_DELIVERIES": "the most own-vehicle deliveries in an exact-model sample",
    "PULP_SAMPLES": "the number of exact-model samples",
    "PULP_SEED": "the sample shuffle seed",
    "PULP_TIME_LIMIT_S": "CBC's time limit per sample (s)",
    "SCENE_NEAR_MIN": "story: nearness to the driving limit (min)",
    "SCENE_FAR_CITY": "story: the distant city whose part load is told",
    "DEMO_MONDAY": "the demo Monday (the headline day on which Lumoda's path-0 TRY is the median)",
}


def _value(x) -> str:
    if isinstance(x, (list, tuple)):
        return "(" + ", ".join(_value(y) for y in x) + ")"
    if isinstance(x, bool) or isinstance(x, str):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return s(x, 2) if x != int(x) else s(x, 1)


def parameters(v: Data) -> None:
    heading("PARAMETERS")
    for name, x in v.k["parameters"].items():
        print(f"  {name} = {_value(x)}  — {PARAMETER_NOTES.get(name, '')}")
    print("  calibration: every arm on the safety margin only (R30); the headline setting comes from calibration and "
          "does not change in the headline")


def calibration(v: Data) -> None:
    heading("CALIBRATION")
    cal = v.k["calibration"]
    print(f"  the {v.days['calibration']} Mondays of 2023, path 0 only. Candidate: capacity and driver breaches 0, "
          f"late ≤ Lumoda's {s(int(cal['lumoda_late0']))}; the cheapest candidate is chosen, at a TRY tie the larger "
          "margin")
    for name in ARMS:
        x = cal["arms"][name]
        chosen = int(x["settings"]["margin_min"])
        sub(f"{ARM_NAMES[name]}: " + (f"safety margin {chosen} min, " + ("passed" if x["passed"] else "DID NOT PASS")
                                      if x["calibrated"] else "not calibrated (Settings())"))
        rows = [[("* " if int(r["margin_min"]) == chosen else "  ") + str(int(r["margin_min"])), mtry(r["cost_try"]),
                 s(int(r["late"])), signed(int(r["late"]) - int(cal["lumoda_late0"])), s(int(r["pushed"])),
                 s(int(r["capacity_breaches"])) + "/" + s(int(r["driver_breaches"])), "yes" if r["candidate"] else "no"]
                for r in x["table"]]
        table(["m (min)", "TRY", "late", "vs Lumoda", "pushed", "cap/drv", "candidate"], rows)


def main_table(v: Data) -> None:
    heading("MAIN TABLE")
    print(f"  headline ({v.days['headline']} Mondays), path median; the gap is the median of the matched gaps per "
          "path; condition: late ≤ Lumoda, on how many of the 5 paths")
    rows = []
    for name in ARMS:
        o = v.headline[name]
        cond = condition(o, v.lum)
        rows.append([ARM_NAMES[name], str(v.margin[name]), mtry(med(o, "cost_try")), mtry(med(o, "cost_routed_try")),
                     mtry(med(o, "cost_part_load_try")), s(med(o, "trips"), 0), s(med(o, "hired_trips"), 0),
                     s(med(o, "km"), 0), pct(med(o, "volume_fill") * 100, 1), pct(med(o, "volume_fill_own") * 100, 1),
                     pct(med(o, "on_time_share") * 100, 2), s(med(o, "deliveries"), 0), s(med(o, "late"), 0),
                     mtry_gap(gap_median(o, v.lum)), pct(gap_pct(o, v.lum), 2), f"{cond.paths_held}/5"])
    table(["arm", "m", "TRY", "routed", "part load", "trips", "hired", "km", "volume fill", "volume fill own",
           "on time", "denominator", "late", "gap", "gap %", "condition"], rows)


def paths_section(v: Data) -> None:
    heading("PATHS")
    print("  arm × path: TRY (TRY m), late, Lumoda's late, excess (late − Lumoda, only on a path exceeding), TRY gap")
    for name in ARMS:
        o = v.headline[name]
        f = gaps(o, v.lum)
        sub(ARM_NAMES[name])
        rows = [[f"path {y}", mtry(o[y]["cost_try"]), s(int(o[y]["late"])), s(int(v.lum[y]["late"])),
                 signed(int(o[y]["late"]) - int(v.lum[y]["late"])) if o[y]["late"] > v.lum[y]["late"] else "—",
                 mtry_gap(f[y]), s(int(o[y]["capacity_breaches"])) + "/" + s(int(o[y]["driver_breaches"]))]
                for y in o]
        table(["path", "TRY", "late", "Lumoda late", "excess", "TRY gap", "cap/drv"], rows)


def headline(v: Data) -> None:
    heading("HEADLINE")
    name, passing = v.headline_arm()
    invalid = v.invalid()
    for i_name, yl in invalid.items():
        print(f"  INVALID: {ARM_NAMES[i_name]} — " + "; ".join(f"path {y}: capacity breaches {a}, driver breaches {b}"
                                                             for y, (a, b) in yl.items()) + " (not in the headline)")
    print("  valid arms passing the condition (by gap): " + (", ".join(ARM_NAMES[x] for x in passing) or "none"))
    if name is None:
        print("  headline: no arm passes the condition")
    else:
        o = v.headline[name]
        f = gaps(o, v.lum)
        fm = gap_median(o, v.lum)
        print(f"  headline arm: {ARM_NAMES[name]} (safety margin {v.margin[name]} min, from calibration)")
        print(f"  TRY gap, path median: {mtry_gap(fm)} = {signed(fm, 0)} TRY; per cent {pct(gap_pct(o, v.lum), 2)} "
              f"({pct(gap_pct(o, v.lum), 1)})")
        print(f"  average per Monday: {signed(fm / v.days['headline'], 0)} TRY "
              f"({signed(fm / v.days['headline'] / 1000, 1)} TRY k) ({v.days['headline']} Mondays)")
        print(f"  Lumoda path median {mtry(med(v.lum, 'cost_try'))} TRY m → {ARM_NAMES[name]} "
              f"{mtry(med(o, 'cost_try'))} TRY m")
        print("  gap per path: " + "; ".join(f"path {y} {mtry_gap(x)}" for y, x in f.items()))
        print(f"  in the published data (path 0): {mtry_gap(f[0])} = {signed(f[0], 0)} TRY "
              f"({pct(f[0] / v.lum[0]['cost_try'] * 100, 2)})")
        print(f"  late, path median: {ARM_NAMES[name]} {s(med(o, 'late'), 0)}, Lumoda {s(med(v.lum, 'late'), 0)}; "
              f"on-time share {pct(med(o, 'on_time_share') * 100, 2)} (denominator {s(med(o, 'deliveries'), 0)}), "
              f"Lumoda {pct(med(v.lum, 'on_time_share') * 100, 2)} (denominator {s(med(v.lum, 'deliveries'), 0)})")
    if name != "K5":
        k5 = condition(v.headline["K5"], v.lum)
        if "K5" in invalid:
            print("  K5 invalid (above), not in the headline")
        if not k5.passed:
            print("  K5 did not pass the late condition: " + "; ".join(f"on path {y} it exceeded by {a} lates"
                                                                       for y, a in k5.excess.items())
                  + f" (held on {k5.paths_held}/5 paths)")
    print("  no TRY price was put on lateness; the late condition is kept apart")


def year_arms(v: Data) -> list[str]:
    """The arms of YEARS: Lumoda, the headline arm, K3 and K5 (without repeats). K3: article 4 says that
    consolidation's margin held by a hair in the calibration year and not in the headline, article 6 shows it
    year by year."""
    name, _ = v.headline_arm()
    return list(dict.fromkeys(["K0", *([name] if name else []), "K3", "K5"]))


def years(v: Data) -> None:
    heading("YEARS")
    arms = year_arms(v)
    print("  per year, with the headline settings (from calibration): Lumoda, the headline arm, K3 and K5. 2023 is "
          "the calibration days (the settings were chosen in 2023, on path 0 only; paths 1–4 were not used in "
          "calibration); 2024 and 2025 are headline days. TRY in TRY m; late with the gap to Lumoda in brackets; gap % "
          "matched per path")
    for scope in ("path 0 (published data)", "path median"):
        sub(scope)
        head = ["year", "Mondays"]
        for name in arms:
            head += [f"{name} TRY", f"{name} late"] if name == "K0" else [f"{name} TRY", f"{name} gap %", f"{name} late"]
            if name != "K0" and scope == "path median":
                head.append(f"{name} condition")
        head.append("denominator")
        rows = []
        for year, x in v.year.items():
            lum = x["arms"]["K0"]
            r = [f"{year} ({'calibration' if x['kind'] == 'calibration' else 'headline'})", s(x["days"])]
            for name in arms:
                o = x["arms"][name]
                if scope.startswith("path 0"):
                    try_, late = o[0]["cost_try"], o[0]["late"]
                    fy = (o[0]["cost_try"] - lum[0]["cost_try"]) / lum[0]["cost_try"] * 100
                    dg = o[0]["late"] - lum[0]["late"]
                else:
                    try_, late, fy = med(o, "cost_try"), med(o, "late"), gap_pct(o, lum)
                    dg = gap_median(o, lum, "late")
                if name == "K0":
                    r += [mtry(try_), s(late, 0)]
                else:
                    r += [mtry(try_), pct(fy, 2), f"{s(late, 0)} ({signed(dg, 0)})"]
                    if scope == "path median":
                        r.append(f"{condition(o, lum).paths_held}/5")
            r.append(s(lum[0]["deliveries"] if scope.startswith("path 0") else med(lum, "deliveries"), 0))
            rows.append(r)
        table(head, rows)


COST_LINE_FIELDS = (("cost_routed_try", "routed"), ("cost_part_load_try", "part load"),
                    ("cost_trip_charge_try", "trip charge"),
                    ("cost_hire_premium_try", "hire premium (inside the trip charge)"), ("cost_km_try", "km"),
                    ("cost_driver_try", "driver hours"))


def cost_lines(v: Data) -> None:
    heading("COST LINES")
    print("  the gap line by line: the median of the matched gaps per path (the sum of the line medians may not give "
          "the median of the total gap); in the published data (path 0) the lines add up. Routed = trip charge + km + "
          "driver hours")
    for name in ARMS[1:]:
        o = v.headline[name]
        sub(ARM_NAMES[name])
        rows = [[label, mtry_gap(gap_median(o, v.lum, field)), mtry_gap(gaps(o, v.lum, field)[0])]
                for field, label in (("cost_try", "total"), *COST_LINE_FIELDS)]
        table(["line", "gap (path median)", "gap (path 0)"], rows)
        share = (gaps(o, v.lum, "cost_part_load_try")[0] / gaps(o, v.lum, "cost_try")[0] * 100
                 if gaps(o, v.lum)[0] else float("nan"))
        print(f"  part load's share of the gap on path 0 {pct(share, 1)}")


def k1(v: Data) -> None:
    heading("K1")
    o, lum = v.headline["K1"], v.lum
    print(f"  Lumoda's trips unchanged, only the order within a trip: stops per trip "
          f"{s(med(lum, 'stop_rows') / med(lum, 'trips'), 2)}; trips whose order can change (2+ stops) "
          f"{s(med(lum, 'trips_2_stops'), 0)} / {s(med(lum, 'trips'), 0)} "
          f"({pct(med(lum, 'trips_2_stops') / med(lum, 'trips') * 100, 1)}); 3+ stops {s(med(lum, 'trips_3_stops'), 0)}")
    print(f"  K1's order minimises the trip's round-trip km: on trips of at most {c.FULL_ENUMERATION_LIMIT} stops "
          "every order is enumerated, above that 2-opt; the departure to the new first stop by Lumoda's rule "
          "(sequence.order_stops, timing.lumoda_departure)")
    print(f"  km gap (path median): {signed(gap_median(o, lum, 'km'), 0)} km ({pct(gap_pct(o, lum, 'km'), 2)}); "
          f"TRY gap {mtry_gap(gap_median(o, lum))} ({pct(gap_pct(o, lum), 2)})")
    print(f"  per Monday: {signed(gap_median(o, lum) / v.days['headline'], 0)} TRY, "
          f"{signed(gap_median(o, lum, 'km') / v.days['headline'], 0)} km")
    cond = condition(o, lum)
    print(f"  late, path median: K1 {s(med(o, 'late'), 0)}, Lumoda {s(med(lum, 'late'), 0)}; the condition held on "
          f"{cond.paths_held}/5 paths"
          + ("" if cond.passed else "; exceeding: " + ", ".join(f"path {y} +{a}" for y, a in cond.excess.items())))


def k2(v: Data) -> None:
    """Article 3 (R42; R41's correction): K2's trips against Lumoda's, duration, the margin held, the cities at the
    limit."""
    heading("K2")
    d = v.k["k2"]
    print(f"  K2: on every trip the departure and the stop order; the departure is the latest time at which, in the "
          f"planned schedule, every stop's handover is at least the safety margin before its window closes (searched "
          f"late to early in steps of {c.DEPARTURE_STEP_MIN} min); a stop that breaks the margin is moved forward "
          "(starting from K1's order); if the margin holds at no departure, the largest of the grid's smaller margins "
          "that holds, if none holds the departure leaving the fewest late stops in the plan (window.k2_window: "
          "window.departure, window.move_forward_sequence; timing.latest_departure)")
    print(f"  the headline plan, matched with Lumoda's trips (day, delivery set): same vehicle type "
          f"{s(int(d['same_type']))}, same hired flag {s(int(d['same_hired']))}, same delivery set (the same stores) "
          f"{s(int(d['same_set']))} / {s(int(d['trips']))} trips (Lumoda {s(int(d['lumoda_trips']))})")
    print(f"  stop order changed {s(int(d['order_changed']))} / {s(int(d['multi_stop']))} (2+ stops)")
    f = d["departure_diff_median_min"]
    print(f"  departure later than Lumoda {s(int(d['departure_later']))}, earlier {s(int(d['departure_earlier']))}, "
          f"the same {s(int(d['departure_same']))} trips; the median departure gap {signed(f, 0)} min "
          f"({signed(f / 60, 1)} hours)")
    L, K = d["duration_h"]["lumoda"], d["duration_h"]["k2"]
    # the gap is the gap of the printed (rounded) values: a reader subtracting the two numbers finds the same
    part = [f"{name} {s(L[a], 0)} → {s(K[a], 0)} hours ({signed(rnd(K[a]) - rnd(L[a]), 0)})" for a, name in
            (("total", "driver hours"), ("wait", "waiting outside the store"), ("rest", "rest"))]
    print(f"  duration, in the published data (path 0): {'; '.join(part)}")
    bucket = d["margin_bucket"]
    order = sorted((k for k in bucket if k != "none"), key=int, reverse=True)
    text = "; ".join(f"{k} min: {s(int(bucket[k]))} trips" for k in order)
    if "none" in bucket:
        text += f"; holding at no margin (with a late stop in the plan): {s(int(bucket['none']))} trips"
    print(f"  safety margin {d['margin_min']} min (from calibration); the largest grid margin held at every stop of "
          f"the trip in the planned schedule: {text}")
    print(f"  stores whose window is shorter than the safety margin {s(int(d['windows_shorter_than_margin']))} / "
          f"{s(int(d['stores']))}")
    print("  the cities at the limit (SCENE (a)): late, path median and path 0; the gap the median of the matched gaps "
          "per path; the most common departure hour band (HH:00–HH:59; trips; by the first stop's city)")

    def band(x, name):
        h = x[f"{name}_departure_hour"]
        return "—" if h is None else f"{int(h):02d}:00–{int(h):02d}:59 ({s(int(x[f'{name}_departure_hour_trips']))})"

    rows = []
    for ci, x in d["cities"].items():
        lg, kg = x["lumoda_late"], x["k2_late"]
        gap = statistics.median(kg[y] - lg[y] for y in lg)
        rows.append([ci, s(statistics.median(lg.values()), 0), s(statistics.median(kg.values()), 0), signed(gap, 0),
                     s(int(lg["0"])), s(int(kg["0"])), band(x, "lumoda"), band(x, "k2")])
    table(["city", "Lumoda late", "K2 late", "gap", "Lumoda late (path 0)", "K2 late (path 0)",
           "Lumoda most common band", "K2 most common band"], rows)
    print("  the departure and the plan of the cities at the limit: the median departure (by the first stop's city; "
          "the day relative to the Monday); shift, the median of K2 − Lumoda departure on matched trips; in the planned "
          "schedule (every multiplier 1) the median margin left to the window's close of the city's deliveries and the "
          "deliveries missing their window (story.window)")

    def minutes(x):
        return "—" if x is None else s(x, 0)

    rows = [[ci, day_clock(x["lumoda_departure_median_min"]), day_clock(x["k2_departure_median_min"]),
             "—" if x["departure_shift_median_min"] is None else signed(x["departure_shift_median_min"], 0),
             minutes(x["lumoda_plan_margin_median_min"]), minutes(x["k2_plan_margin_median_min"]),
             s(int(x["lumoda_plan_late"])), s(int(x["k2_plan_late"]))] for ci, x in d["cities"].items()]
    table(["city", "Lumoda departure", "K2 departure", "shift (min)", "Lumoda plan margin (min)",
           "K2 plan margin (min)", "Lumoda late in plan", "K2 late in plan"], rows)


def k3(v: Data) -> None:
    """Article 4 (R42): K3's method, its trips, the multi-city trips and their lates, the cities at the limit, the
    city pair."""
    heading("K3")
    d = v.k["k3"]
    print("  K3: per day every routed delivery starts on a one-stop trip (Lumoda's part load stays part load; a "
          "delivery that does not fit a vehicle is split by Lumoda's rule: the full pieces go on their own trips, only "
          "the remaining piece enters the merging; consolidation.initial_routes); the savings s(a, b) = km(DC, a) + "
          f"km(b, DC) − λ × km(a, b) (λ = {s(c.SAVINGS_LAMBDA, 1)}), scanned once from large to small; if a is one "
          "trip's last stop and b another trip's first, the two trips merge if all these hold: the load fits the "
          "smallest of the vehicles the stores accept that carries it (pallets, volume, weight); K2's rule picks the "
          "departure and the merged trip leaves no more late stops in the plan (margin 0) than the sum of its parts; "
          "the planned driving does not exceed the weekly driving limit; the planned TRY is lower than the sum of the "
          "parts'; then K2's trip step on every trip (consolidation.k3_consolidation: consolidation.savings, "
          "consolidation.merge, window.within_driving_limit, window.choose_trip)")
    print(f"  safety margin {d['margin_min']} min (from calibration); weekly driving limit "
          f"{s(d['weekly_driving_min'], 0)} min ({s(d['weekly_driving_min'] / 60, 0)} hours)")
    o3, o0 = v.headline["K3"][0], v.lum[0]
    print(f"  trips (planned, independent of the path; the path-0 measurement): trips K3 {s(int(o3['trips']))}, Lumoda "
          f"{s(int(o0['trips']))}; stops per trip K3 {s(o3['stop_rows'] / o3['trips'], 2)}, Lumoda "
          f"{s(o0['stop_rows'] / o0['trips'], 2)}; trips calling at more than one city K3 "
          f"{s(int(d['multi_city_trips']))} / {s(int(d['trips']))} ({pct(d['multi_city_trips'] / d['trips'] * 100, 1)}), "
          f"Lumoda {s(int(v.k['scene']['lumoda']['multi_city_trips']))}")
    multi_share = statistics.median(d["late_multi_city"][y] / d["late"][y] * 100 for y in d["late"] if d["late"][y])
    print(f"  deliveries with a share on a multi-city trip {s(int(d['multi_city_deliveries']))} / "
          f"{s(int(d['deliveries']))} ({pct(d['multi_city_deliveries'] / d['deliveries'] * 100, 1)}); late (path "
          f"median) {s(statistics.median(d['late'].values()), 0)}, of which on multi-city trips "
          f"{s(statistics.median(d['late_multi_city'].values()), 0)}; the median of the multi-city share per path "
          f"{pct(multi_share, 1)}")
    print("  the cities at the limit (SCENE (a)): late, path median; the gap the median of the matched gaps per path; "
          "routed deliveries and those on multi-city trips; the most common shared city: on the same multi-city trip "
          "(trips; before: the city before its partner)")
    rows = []
    for ci, x in d["cities"].items():
        lg, kg = x["lumoda_late"], x["k3_late"]
        shared = sorted(x["shared"].items(), key=lambda kv: (-kv[1]["trips"], _city_key(kv[0])))
        top = "—" if not shared else (f"{shared[0][0]} {s(int(shared[0][1]['trips']))} "
                                      f"(before {s(int(shared[0][1]['before']))})")
        rows.append([ci, s(statistics.median(lg.values()), 0), s(statistics.median(kg.values()), 0),
                     signed(statistics.median(kg[y] - lg[y] for y in lg), 0), s(int(x["deliveries"])),
                     s(int(x["multi_city_deliveries"])), top])
    table(["city", "Lumoda late", "K3 late", "gap", "deliveries", "on multi-city trips", "most common shared city"],
          rows)
    print("  the tours of the cities at the limit (tour: the cities a trip calls at, in order; the city's deliveries "
          "on that tour and their lates, path median; the two tours with most lates):")
    for ci, x in d["cities"].items():
        tour = sorted(x["tours"].items(),
                      key=lambda kv: (-statistics.median(kv[1]["late"].values()), -kv[1]["deliveries"],
                                      _tour_key(kv[0])))[:2]
        if tour:
            print(f"    {ci}: " + "; ".join(f"{name} {s(int(z['deliveries']))} deliveries, "
                                          f"{s(statistics.median(z['late'].values()), 0)} late" for name, z in tour))
    print(f"  deliveries missing their window in the plan (every multiplier 1) K3 {s(int(d['plan_late']))}; Mondays "
          f"with a hired vehicle (planned measurement) Lumoda {s(int(d['hired_mondays']['K0']))} / "
          f"{s(int(d['mondays']))}, K3 {s(int(d['hired_mondays']['K3']))} / {s(int(d['mondays']))}")

    def ratio(k_: str) -> str:
        x = d["position"][k_]
        g = statistics.median(x["late"].values())
        return (f"{s(g, 0)} / {s(int(x['deliveries']))} "
                f"({pct(g / x['deliveries'] * 100, 1) if x['deliveries'] else '—'})")

    print("  late (path median) / deliveries by the position of the delivery's city on its trip (story.consolidation; "
          f"a split delivery with its first piece's trip): on one-city trips {ratio('single')}; on multi-city trips "
          f"1st city {ratio('1')}, 2nd city {ratio('2')}, 3rd and later city {ratio('3+')}")
    p = d["pair"]
    if p is None:
        print("  no city pair (fewer than two routed cities at the limit)")
        return
    a, b = p["city"], p["neighbour"]
    print(f"  city pair {a} and {b}: the routed city at the limit Lumoda is latest in on path 0 and the routed city at "
          f"the limit nearest to it (story.consolidation); km, the median over the stores: DC → {a} "
          f"{s(p['km_dc_city'], 0)} km, {b} → DC {s(p['km_neighbour_dc'], 0)} km, {a} ↔ {b} {s(p['km_between'], 0)} km; "
          f"savings {s(rnd(p['km_dc_city']) + rnd(p['km_neighbour_dc']) - c.SAVINGS_LAMBDA * rnd(p['km_between']), 0)} "
          f"km (with the printed km, λ = {s(c.SAVINGS_LAMBDA, 1)}; the distance table "
          + ("symmetric: a → b = b → a)" if p["distance_symmetric"] else "not symmetric)"))
    print(f"  pallets, median per Monday: {a} {s(p['pallets_city_median'], 0)}, {b} {s(p['pallets_neighbour_median'], 0)}; "
          f"the largest vehicle both cities' stores accept {s(p['capacity_pallets'], 0)} pallets; Mondays with deliveries "
          f"to both {s(int(p['both_mondays']))}, of which their loads fit one vehicle {s(int(p['fitting_mondays']))}; "
          f"trips calling at both in K3 {s(int(p['shared_trips']))} ({s(int(p['shared_mondays']))} Mondays); of those "
          f"Mondays their loads fit one vehicle on {s(int(p['shared_fitting_mondays']))}, {a}'s load alone exceeds the "
          f"vehicle on {s(int(p['shared_city_over_mondays']))}"
          + (f"; on those Mondays {a}'s split deliveries {s(int(p['shared_city_split']))}, trips carrying {a}'s "
             f"deliveries per Monday {s(min(p['shared_city_trips']))}–{s(max(p['shared_city_trips']))} "
             f"(median {s(statistics.median(p['shared_city_trips']), 0)})" if p["shared_city_trips"] else ""))


def _city_key(city: str):
    return ordering.key("city", city)


def _tour_key(tour: str):
    return ordering.key("tour", tour)


def _regions_key(label: str):
    """A sample's regions (`a/b`) in the Turkish order of their labels: the Turkish `groupby` sorts the joined
    Turkish text, which orders as the tuple of the regions' ranks."""
    return tuple(ordering.key("region", r) for r in label.split("/"))


def _measured_gap(o: dict[int, dict], base: dict[int, dict]) -> str:
    """The measured gap of two arms (total, routed, part load): the median of the matched gaps per path."""
    return ", ".join(f"{name} {mtry_gap(gap_median(o, base, field))}" for field, name in
                     (("cost_try", "total"), ("cost_routed_try", "routed"), ("cost_part_load_try", "part load")))


def k4(v: Data) -> None:
    """Article 5 (R42, R17): K4's method, the distant delivery's option alone, those moved to an own vehicle, the
    type, K4 − K3."""
    heading("K4")
    d = v.k["k4"]
    print("  K4: K3's consolidation, and on top: Lumoda's part-load delivery also becomes a merge candidate with a "
          "one-stop own-vehicle trip (one that does not fit a vehicle or is over the driving limit alone is no "
          "candidate); left alone, it stays part load if its own vehicle is not cheaper than part load or it is late "
          "in the plan (R18); Lumoda's routed delivery is not pushed to part load; on every trip every vehicle type "
          "the stores accept that carries the load is tried (order and departure by K2's trip step); per day every "
          "trip starts with its cheapest type, then moving a trip to another type with an idle own vehicle is taken, "
          "the move lowering the day's TRY most first, while it lowers it (hired: if the own fleet of that type is "
          f"full, the trip charge × {s(v.k['costs']['hire_premium'], 2)}) (vehicle.k4_vehicle: "
          "vehicle.distant_candidates, vehicle.own_vehicle_allowed, vehicle.type_options, vehicle.choose_fleet)")
    print(f"  the distant delivery, alone (story.vehicle: vehicle.distant_candidates, with K4's settings): Lumoda's "
          f"part-load deliveries {s(int(d['lumoda_part_load']))}; candidates for an own-vehicle trip alone "
          f"{s(int(d['candidates']))}; own-vehicle TRY ÷ part-load TRY, median {s(d['ratio_median'], 2)}; cheaper than "
          f"part load alone {s(int(d['alone_cheaper']))}; staying part load though cheaper because late in the plan "
          f"(R18) {s(int(d['alone_cheaper_late_in_plan']))}")
    city = ", ".join(f"{ci} {s(int(n))}" for ci, n in d["to_own_vehicle_city"].items())
    print(f"  in K4 deliveries moved from Lumoda's part load to an own vehicle {s(int(d['to_own_vehicle']))}"
          + (f" ({city})" if city else "")
          + f"; trips carrying them {s(int(d['to_own_vehicle_trips']))}, carrying only such deliveries "
          f"{s(int(d['only_distant_trips']))}; late among these deliveries (path median) "
          f"{s(statistics.median(d['to_own_vehicle_late'].values()), 0)}")
    print(f"  vehicle type: trips going in a type larger than the smallest fitting type that carries the load "
          f"(timing.fitting_types) {s(int(d['larger_type']))} / {s(int(d['trips']))}")
    print(f"  K4 − K3, the median of the matched gaps per path: {_measured_gap(v.headline['K4'], v.headline['K3'])}")
    p3, p4 = d["planned"]["K3"], d["planned"]["K4"]
    f = p4["total"] - p3["total"]
    print(f"  K4 − K3, planned (multipliers 1, independent of the path): total {mtry_gap(f)} = {signed(f, 0)} TRY, "
          f"routed {mtry_gap(p4['routed'] - p3['routed'])}, part load {mtry_gap(p4['part_load'] - p3['part_load'])}; "
          f"K3 {mtry(p3['total'])}, K4 {mtry(p4['total'])} TRY m")


def k5(v: Data) -> None:
    """Article 6 (R42, R43): K5's method (local search) and what it adds to K4 (measured K5 − K4, matched)."""
    heading("K5")
    a = v.k["settings"]["K5"]
    print("  K5: a local search per day on top of K4's day; in every round three moves are tried in this order: move "
          "(a stop of one trip to any position of another trip), swap (one stop of each of two trips trade places), "
          "intra-trip 2-opt (a stretch of a trip's stops is reversed); no new trip is opened, a trip left empty is "
          "dropped; Lumoda's part-load delivery can move to part load and from part load to a trip; Lumoda's routed "
          "delivery is not pushed to part load; the move's trips hold K3's conditions (fit a vehicle; leave no more "
          "late stops in the plan at margin 0 than the trips they replace; the planned driving does not exceed the "
          "driving limit) and the day's late stops in the plan do not grow; the vehicle types are chosen again by K4's "
          "fleet step; the first move lowering the day's planned TRY is applied and a new round starts; at most "
          f"{s(int(a['local_rounds']))} rounds (LOCAL_ROUNDS), a round without a move ends the search "
          "(local_search.k5_combined: local_search.search_day)")
    print(f"  safety margin {int(a['margin_min'])} min (from calibration)")
    print(f"  K5 − K4, the median of the matched gaps per path: {_measured_gap(v.headline['K5'], v.headline['K4'])}")


def binding(v: Data) -> None:
    heading("BINDING DIMENSION")
    print("  the trip's fullest dimension (load ÷ the type's capacity; pallets, volume, weight) and total load ÷ total "
          "capacity; the planned load, independent of the path (path 0)")
    rows = []
    for name in ARMS:
        o = v.headline[name][0]
        n = o["trips"]
        rows.append([ARM_NAMES[name], s(int(n))]
                    + [f"{s(int(o[f'binding_{b}']))} ({pct(o[f'binding_{b}'] / n * 100, 1)})"
                       for b in ("pallets", "volume", "weight")]
                    + [pct(o[f"fill_{b}"] * 100, 1) for b in ("pallets", "volume", "weight")])
    table(["arm", "trips", "pallets bind", "volume binds", "weight binds", "pallet fill", "volume fill",
           "weight fill"], rows)


def curve(v: Data) -> None:
    heading("CURVE")
    g5 = v.margin["K5"]
    print(f"  K5, the safety-margin grid; headline, 5 paths; TRY and late the path median; the gap matched. No point "
          f"picks the headline (the headline's setting comes from calibration: {g5} min). Lumoda: TRY "
          f"{mtry(med(v.lum, 'cost_try'))}, late {s(med(v.lum, 'late'), 0)}")
    rows = []
    for g, o in sorted(v.curve.items()):
        cond = condition(o, v.lum)
        rows.append([f"{g}" + (" ← calibration" if g == g5 else ""), mtry(med(o, "cost_try")),
                     mtry_gap(gap_median(o, v.lum)), pct(gap_pct(o, v.lum), 2), s(med(o, "late"), 0),
                     signed(med(o, "late") - med(v.lum, "late"), 0), pct(med(o, "on_time_share") * 100, 2),
                     f"{cond.paths_held}/5"])
    table(["m (min)", "TRY", "gap", "gap %", "late", "late − Lumoda", "on time", "condition"], rows)


def distance(v: Data) -> None:
    heading("DISTANCE TO OPTIMUM")
    t = v.k["exact"]
    print(f"  at safety margin 0 ({t['margin_min']} min; R24), path 0 (published data), with the planned TRY: K5 ↔ the "
          f"exact model (PuLP/CBC) on samples of {c.PULP_MIN_DELIVERIES}–{c.PULP_MAX_DELIVERIES} deliveries that K5 "
          "takes by own vehicle in one region on one Monday")
    print(f"  the sample rule (R26, R29): the (day, region) sets of the headline Mondays, the deliveries going by own "
          f"vehicle in K5's full-day plan (Settings(), margin 0): {s(t['sets'])} sets; of "
          f"{c.PULP_MIN_DELIVERIES}–{c.PULP_MAX_DELIVERIES} deliveries {s(t['in_range'])} ("
          + ", ".join(f"{b} {s(n)}" for b, n in t["in_range_region"].items()) + "); dropped by the buildability filter "
          f"(every piece Lumoda routes has a route of its own without a breach) {s(t['in_range'] - t['buildable'])}; "
          f"(date, region) order, shuffled with seed {c.PULP_SEED}, the first {c.PULP_SAMPLES}: {s(t['chosen'])} "
          f"samples; CBC {c.PULP_TIME_LIMIT_S} s per sample")
    u = pd.DataFrame(t["rows"])
    rows = []
    for r in u.itertuples():
        if r.optimal:
            gap = pct(r.gap_pct, 2)
        elif _none(r.lower_bound):
            gap = "— (no lower bound)"
        else:
            gap = "at most " + pct(r.gap_pct, 2)
        rows.append([r.sample, s(int(r.n)), s(r.k5_cost, 0), s(r.exact_cost, 0), s(r.lower_bound, 0),
                     "yes" if r.optimal else "no", gap, s(r.time_s, 1)])
    table(["sample", "n", "K5 TRY", "exact TRY", "lower bound", "optimal", "gap", "time s"], rows)
    known = u[~u.gap_pct.isna()]
    print(f"  solved to optimality {s(int(u.optimal.sum()))}/{s(len(u))}"
          + ("" if u.optimal.all() else "; the gap of those not optimal against the lower bound: at most"))
    print(f"  gap: mean {percent(known.gap_pct.mean())}, median {percent(known.gap_pct.median())}, largest "
          f"{percent(known.gap_pct.max())}; samples where K5 is dearer than the optimum "
          f"{s(int((known.gap_pct > 1e-9).sum()))}/{s(len(known))}")
    base = known.exact_cost.where(known.optimal, known.lower_bound)
    print(f"  gap over the total TRY {percent((known.k5_cost.sum() - base.sum()) / base.sum() * 100)}")
    u["region"] = u["sample"].str.split(" ", n=1).str[1]
    known_u = u[~u.gap_pct.isna()]
    for b in sorted(set(known_u.region), key=_regions_key):
        x = known_u[known_u.region == b]
        print(f"  {b}: {s(len(x))} samples, mean {pct(x.gap_pct.mean(), 2)}, largest {pct(x.gap_pct.max(), 2)}")
    print(f"  sentence: \"on small samples the heuristic is on average within {pct(known.gap_pct.mean(), 1)} of the "
          f"best\" (at safety margin 0; on the small days of the distant regions)")


VEHICLE = {}  # the English vehicle labels print as they are (the Turkish `ARAC` maps `tir` → `tır` for print)
WEEKDAY = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def clock(minutes: float) -> str:
    """The minute of the day → "HH:MM" (a minute beyond 1440 is the next day's time)."""
    d = int(round(minutes)) % 1440
    return f"{d // 60:02d}:{d % 60:02d}"


def day_clock(minutes: float | None) -> str:
    """Minutes from the Monday's 00:00 → "Tuesday 09:31"; None → "—"."""
    if minutes is None:
        return "—"
    d = int(round(minutes))
    return f"{DAYS[d // 1440 % 7]} {clock(d)}"


def scene(v: Data) -> None:
    heading("SCENE")
    h = v.k["scene"]
    print(f"  (a) the cities within ± {c.SCENE_NEAR_MIN} min of the driving limit ({s(h['limit_min'] / 60, 0)} hours = "
          f"{s(h['limit_min'], 0)} min) (planned driving from the DC to the store, the median over the stores); Lumoda, "
          "headline, path 0:")
    table(["city", "driving min", "late", "routed deliveries"],
          [[ci, s(x["driving_min"], 0), s(int(x["late"])), s(int(x["deliveries"]))]
           for ci, x in h["near_cities"].items()])
    print(f"  latest: {h['city']} — planned driving {s(h['driving_min'], 0)} min ({s(h['driving_min'] / 60, 1)} "
          f"hours); on {h['day_count']} Mondays {s(int(h['late']))} late deliveries / {s(int(h['deliveries']))} routed "
          f"deliveries ({pct(h['late'] / h['deliveries'] * 100, 1)}), {s(int(h['trips']))} trips")
    print(f"  (b) {h['far_city']}: part-load TRY {mtry(h['far_part_load_try'])} TRY m ({h['day_count']} Mondays), "
          f"{s(h['far_part_load_try_per_monday'], 0)} TRY per Monday; part-load deliveries "
          f"{s(int(h['far_part_load_deliveries']))}, {s(h['far_part_load_pallets'], 0)} pallets; "
          f"{pct(h['far_part_load_try'] / h['part_load_try'] * 100, 1)} of all Lumoda's part-load TRY")
    print(f"  no lateness is claimed for {h['far_city']}: part load has no time model")
    print(f"  {h['far_city']}: planned driving {s(h['far_driving_min'], 0)} min ({s(h['far_driving_min'] / 60, 1)} "
          f"hours; {s(h['far_driving_min'] / h['limit_min'], 1)} times the daily driving limit); routed deliveries at "
          f"Lumoda {s(int(h['far_routed_deliveries']))}")
    bands = [f"{s(a, 0)}–{s(u, 0)} km {s(t, 0)} TRY" if u is not None else f"{s(a, 0)}+ km {s(t, 0)} TRY"
             for a, u, t in h["part_load_tariff"]]
    print(f"  part-load tariff (per pallet, by km band from the DC): {'; '.join(bands)}")
    print(f"  of the stores Lumoda gives to part load the nearest to the DC {s(h['part_load_nearest_km'], 0)} km; of "
          f"those it routes the farthest {s(h['routed_farthest_km'], 0)} km")
    L = h["lumoda"]
    print(f"  (c) Lumoda, headline, path 0: trips {s(int(L['trips']))} / {s(int(L['mondays']))} Mondays = "
          f"{s(L['trips_per_monday'], 1)} per Monday")
    band = ", ".join(f"{k} {s(int(n))}" for k, n in L["departure_band"].items())
    print(f"  departure (minutes from the Monday's 00:00): {s(L['departure_min_earliest'], 0)}–"
          f"{s(L['departure_min_latest'], 0)}; trips leaving the next day (Tuesday) "
          f"{s(int(L['next_day_departures']))} / {s(int(L['trips']))}; Tuesday departure time: {band}")
    print(f"  trips calling at more than one city {s(int(L['multi_city_trips']))} / {s(int(L['trips']))}")
    print(f"  hired trips {s(int(L['hired_trips']))}; (Monday, vehicle type) sets with a hired trip "
          f"{s(int(L['hired_sets']))}, of which every own vehicle of that type is on a trip "
          f"{s(int(L['hired_sets_fleet_full']))}")
    print(f"  driver rule: daily driving {s(h['limit_min'], 0)} min, daily rest {s(L['daily_rest_min'], 0)} min")
    print("  the trips of the cities at the limit (trips, by the city they call at; departure and arrival times as the "
          "day relative to the Monday):")
    table(["city", "trips", "Mondays with deliveries", "one-trip Mondays", "Mondays with lates", "vehicles",
           "most common departure", "trips with a rest", "most common arrival", "window opening", "window closing"],
          [[ci, s(int(x["trips"])), s(int(x["mondays"])), s(int(x["one_trip_mondays"])),
            s(int(x["late_mondays"])), ", ".join(f"{VEHICLE.get(a, a)} {s(int(n))}" for a, n in x["vehicles"].items()),
            f"{x['departure_hour']:02d}:00 ({s(int(x['departure_hour_trips']))})", s(int(x["rested_trips"])),
            f"{WEEKDAY.get(x['arrival_day'], x['arrival_day'])} ({s(int(x['arrival_day_deliveries']))})",
            "–".join(clock(m) for m in x["window_start_min"]), "–".join(clock(m) for m in x["window_end_min"])]
           for ci, x in h["near_cities"].items()])


def demo(v: Data) -> None:
    heading("DEMO")
    d = v.k["demo"]
    print(f"  {date(d['day'])}, path 0. Reason: on the headline Mondays, by Lumoda's path-0 TRY, rank {d['rank']} / "
          f"{d['day_count']} (median {d['median_rank']}): {s(d['day_cost_try'], 0)} TRY; an ordinary Monday")
    print("  the demo's arms (R36): Lumoda, the headline arm K2 and K5; the demo cards come from these rows (TRY k one "
          "decimal; the fill card is pallet fill, the binding dimension: R37)")
    rows = []
    for name in runner.DEMO_ARMS:
        o = d["arms"][name]["summary"]
        rows.append([ARM_NAMES[name], s(int(o["trips"])), s(int(o["hired_trips"])), s(o["cost_try"], 0),
                     s(o["cost_try"] / 1000, 1), s(o["cost_routed_try"], 0), s(o["cost_part_load_try"], 0),
                     s(int(o["part_load_deliveries"])), pct(o["fill_pallets"] * 100, 1),
                     pct(o["volume_fill"] * 100, 1), s(o["km"], 0), s(int(o["late"]))])
    table(["arm", "trips", "hired", "TRY", "TRY k", "routed", "part load", "part-load deliveries", "pallet fill",
           "volume fill", "km", "late"], rows)
    k0 = d["arms"]["K0"]["summary"]
    for name in runner.DEMO_ARMS[1:]:
        o = d["arms"][name]["summary"]
        print(f"  {ARM_NAMES[name]}: gap: {signed(o['cost_try'] - k0['cost_try'], 0)} TRY "
              f"({pct((o['cost_try'] - k0['cost_try']) / k0['cost_try'] * 100, 2)}), trips "
              f"{signed(int(o['trips']) - int(k0['trips']))}")


def all157(v: Data) -> None:
    heading("157 DAYS")
    print(f"  a secondary line: {v.days['all']} Mondays (calibration included), with the headline settings, 5 paths; "
          "path median")
    lum = v.all["K0"]
    rows = []
    for name in ARMS:
        o = v.all[name]
        cond = condition(o, lum)
        rows.append([ARM_NAMES[name], mtry(med(o, "cost_try")), mtry_gap(gap_median(o, lum)), pct(gap_pct(o, lum), 2),
                     s(med(o, "late"), 0), f"{cond.paths_held}/5"])
    table(["arm", "TRY", "gap", "gap %", "late", "condition"], rows)


def limits(v: Data) -> None:
    heading("LIMITS")
    for x in ("only Monday deliveries are measured; outside Mondays Lumoda's rule stays",
              "part load has no time model: whether a part-load delivery is late is not measured; pushing what Lumoda "
              "routes to part load counts as late",
              "no TRY price was put on lateness: the late count is a separate condition (≤ Lumoda on each of the five "
              "paths)",
              "a vehicle's identity does not carry across Mondays: every Monday is one wave; the weekly driving limit "
              "is checked per trip",
              "the distance to optimum (PuLP) is with the planned cost, at safety margin 0 and on small samples; not "
              "the measured TRY",
              "the source is the DC only; the delivery day, the frequency and the DC's ready time do not change",
              "calibration in 2023 only, on path 0; the headline (2024–2025, 5 paths) is out of sample"):
        print(f"  - {x}")


_SUM_TOL = 1e-9  # relative: the sum of the years and the whole's measurement part only by the order of addition


def _same_sum(parts: list[float], whole: float) -> bool:
    return abs(sum(parts) - whole) <= _SUM_TOL * max(1.0, abs(whole))


def years_add_up(v: Data) -> bool:
    """The years' measurements add up to the headline's and the calibration's (every arm, every path)."""
    head = [y for y, x in v.year.items() if x["kind"] == "headline"]
    cal = [y for y, x in v.year.items() if x["kind"] == "calibration"]
    if (sum(v.year[y]["days"] for y in head) != v.days["headline"]
            or sum(v.year[y]["days"] for y in cal) != v.days["calibration"]):
        return False
    for name in ARMS:
        for field in ("cost_try", "late", "deliveries"):
            for path in c.PATHS:
                if not _same_sum([float(v.year[y]["arms"][name][path][field]) for y in head],
                                 float(v.headline[name][path][field])):
                    return False
            if not _same_sum([float(v.year[y]["arms"][name][0][field]) for y in cal],
                             float(v.k["calibration_path0"][name][field])):
                return False
    return True


def conservation_section(v: Data) -> None:
    heading("CONSERVATION")
    k = v.k
    invalid = v.invalid()
    checks: list[tuple[str, bool]] = []
    measurements = [("calibration", name, 0, o) for name, o in k["calibration_path0"].items()]
    measurements += [("headline", name, y, o) for name, x in v.headline.items() for y, o in x.items()]
    measurements += [("all157", name, y, o) for name, x in v.all.items() for y, o in x.items()]
    measurements += [("curve", "K5", y, o) for g, x in v.curve.items() for y, o in x.items()]
    measurements += [(f"year{year}", name, y, o) for year, x in v.year.items() for name, oy in x["arms"].items()
                     for y, o in oy.items()]
    clean = [(b, name, y) for b, name, y, o in measurements if not (o["capacity_breaches"] or o["driver_breaches"])]
    dirty = [(b, name, y) for b, name, y, o in measurements if o["capacity_breaches"] or o["driver_breaches"]]
    checks.append(("measurements with breaches only in arms INVALID in the headline",
                   all(name in invalid for _, name, _ in dirty)))
    checks.append(("K0's path-0 trips equal the published lumoda_route_cost", k["conservation"]["k0_path0_published"]))
    checks.append(("K0's late count is the published lumoda_route_stop's deliveries not on time",
                   k["conservation"]["k0_late_measured"] == k["conservation"]["k0_late_published"]))
    checks.append(("calibration's lumoda_late0 is K0's path-0 calibration measurement",
                   int(k["calibration"]["lumoda_late0"]) == int(k["calibration_path0"]["K0"]["late"])))
    checks.append(("the late count of calibration's chosen row is calibration_path0's (same setting, same measurement)",
                   all(int(next(r["late"] for r in x["table"] if r["identity"] == x["settings"]["identity"]))
                       == int(k["calibration_path0"][name]["late"]) for name, x in k["calibration"]["arms"].items())))
    checks.append(("the headline settings are calibration's settings",
                   all(k["settings"][name]["identity"] == k["calibration"]["arms"][name]["settings"]["identity"]
                       for name in ARMS)))
    checks.append(("the curve's calibration point is the headline's K5 measurement",
                   v.curve.get(v.margin["K5"]) == v.headline["K5"]))
    checks.append(("the curve's grid is GRID_MARGIN_MIN", sorted(v.curve) == list(c.GRID_MARGIN_MIN)))
    checks.append(("day counts 52 / 105 / 157",
                   (v.days["calibration"], v.days["headline"], v.days["all"]) == (52, 105, 157)))
    day_set = {"calibration": "calibration", "headline": "headline", "curve": "headline", "all157": "all"}
    checks.append(("every measurement on every day of its day set",
                   all(o["days"] == (v.year[b[4:]]["days"] if b.startswith("year") else v.days[day_set[b]])
                       for b, _, _, o in measurements)))
    checks.append(("years: 2024 + 2025 add up to the headline, 2023 to the path-0 calibration measurement (TRY, late, "
                   "denominator); year days 52 / 105", years_add_up(v)))
    checks.append(("paths 0–4", all(sorted(x) == list(c.PATHS) for x in [*v.headline.values(), *v.all.values(),
                                                                         *v.curve.values()])))
    checks.append(("K0's gap is 0 on every path", all(abs(x) < _TOL for x in gaps(v.lum, v.lum).values())))
    u = pd.DataFrame(k["exact"]["rows"])
    checks.append(("exact at safety margin 0 (R24)", int(k["exact"]["margin_min"]) == 0))
    checks.append(("exact ≤ K5 on every sample", bool((u.exact_cost <= u.k5_cost + _TOL).all())))
    checks.append(("lower bound ≤ exact", bool((u.lower_bound.isna() | (u.lower_bound <= u.exact_cost + 1e-4)).all())))
    checks.append(("the demo day is the headline Monday with Lumoda's median TRY",
                   k["demo"]["rank"] == k["demo"]["median_rank"]))
    checks.append(("the parameters are today's constants", all(json.dumps(getattr(c, name)) == json.dumps(x)
                                                               for name, x in k["parameters"].items())))
    n = conservation(checks)
    print(f"  {n} checks held: " + "; ".join(name for name, _ in checks))
    if dirty:
        print(f"  on {s(len(clean))} / {s(len(measurements))} measurements (block × arm × path) capacity breaches = "
              f"driver breaches = 0; with breaches: {s(len(dirty))}; INVALID: {', '.join(invalid)}")
    else:
        print(f"  on {s(len(clean))} measurements (block × arm × path) capacity breaches = driver breaches = 0; the "
              "weekly driving limit produced no driver breach")
    print(f"  plan cache: {s(int(k['plan_files']))} day plans, each passed the plan check; freshness: arm code, "
          "measurement code, runner code, calibration code and the layer's meta.json are today's")


SECTIONS = (discovery, lumoda, cost, parameters, calibration, main_table, paths_section, headline, years, cost_lines,
            k1, k2, k3, k4, k5, binding, curve, distance, scene, demo, all157, limits, conservation_section)


def body(v: Data) -> None:
    print("ROUTE OPTIMISATION — report (output/run.json)")
    for section in SECTIONS:
        section(v)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, default=RUN)
    a = p.parse_args(argv)
    try:
        v = Data(read(a.run))
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError) as e:
        print(f"Missing: run.json format: {type(e).__name__}: {e}", file=sys.stderr)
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
