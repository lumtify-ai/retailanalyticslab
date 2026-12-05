"""The story's scene: the option × store cells where the E1 curve stays furthest above the truth (K10).

    scene_chart(e, curve, sub="Jumper", phases=None)   -> DataFrame   pure: the measurement of every cell
    cell_weeks(e, curve, option, store, wave)          -> DataFrame   a cell's phase 2 weeks
    lesson_carriers(chart)                             -> DataFrame   filter: the cells that carry the lesson
    sort_candidates(chart, one_option=True)            -> DataFrame   ranking from the two printed ratios
    scene_candidates(path=0, season="AW24", n=5)       -> DataFrame   the candidate list the controller picks from
    e1_curve(path, season, setup=None)                 -> DataFrame   E1's cached curve
    location(chart, scene)                  -> dict   pure: the scene's place in the pool
    record(candidates, chart, weeks, ...)   -> dict   pure: the content of `output/scene.json`
    scene_record(path=0, season="AW24", n=5) -> dict  a record from the real measurement (referee + cached curve)
    write(setup=None, ...)                  -> Path   writes the record to `output/scene.json` (CLI)

    cd cases\\life-cycle-curve
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.story   # output/scene.json

**The report's SCENE section** is printed from this record (`report.py`): the report reads no data and runs
no simulation, so the scene, like the other measurements (`analysis.json`, `game.json`), comes from a JSON.
The record carries the digest of this module and of `metrics` in its `code` field; the report rejects an
old record. **What nails the scene as the head of the candidate list** (round 1 review I1). The record reads
the scene **twice** (`candidates[0]` and the same cell's chart row) but **derives it once** (the head of
`sort_candidates`): the report's conservation check comparing the two copies is therefore true by
construction *for the writing side*, and only catches an old or hand-edited `scene.json`. What catches a
drift of the measurement is `tests/test_story.py`'s `test_scene_record_carries_the_first_candidate`: it
recomputes the record on disk live with `scene_record`, compares byte by byte and matches it field by field
with the first row of `scene_candidates`. The report must tell this chain as it is.

**On the measurement side** (`tests/test_leak.py` `MEASURE_MODULES`): it reads the hidden truth through
`referee.trend`, so the decision modules (`curve`, `exposure`) cannot import it. It makes no curve and does
not change the measurement: `game.CURVE_MODULES` and the measurement digests do **not see** this file (the
cached curves and the measurements in `output/game.json` do not become invalid when this file is added).

**Why Jumper (F4).** In the report's `arm × subcategory` table AW24's heaviest subcategory is Jumper (λ0
weight 23.75%) and in the `phase 2 bias × subcategory` table the subcategory where E1 is most biased is
Jumper too (2.344). So the scene is chosen from Jumper; the `sub` parameter can measure another subcategory
too.

**What a cell is.** A row of `referee.trend` (store × SKU × week) is at size level; the scene is at option
level, so an option's sizes are **summed** (`days` is the same across sizes: the same option is open in the
same store on the same days, so `days` is taken with `max`, `lam0` and `lam0_trend` are summed).

**Ratios.** The same as the report's `phase ÷ window` rule (`metrics`): the window the 4 weeks before the
decision, phase 2 the markdown period (`metrics.PHASES[season][wave]`, half-open week ranges).

    window_rate    = Σ_window lam0_trend ÷ Σ_window days        (daily trend)
    actual_ratio   = (Σ_phase2 lam0_trend ÷ Σ_phase2 days) ÷ window_rate
    e1_ratio       = the curve's phase 2 mean ÷ the curve's window mean
    excess         = e1_ratio − actual_ratio                     (both at their printed decimals)

The curve is read with the consumer's chain (subcategory → category → line → flat 1): the E1 curve a cell
sees is its group's curve, so `e1_ratio` is the same at option-wave level and the **truth** makes the
difference between cells. The chain is read with `metrics`'s own helpers (`_chains`, `_read`) — not copied:
the curve the scene reads cannot drift from the curve the report measures. `excess` is computed from the two
printed ratios (three decimals): the candidate list can be re-sorted from its own columns.

**What `excess_expected_units` means.** (The column was born as `unsold_units`; the controller renamed it
under R29. "Unsold units" is the name of a **balance** and pulled the article towards a "351 units were left
on the shelf" sentence; what is measured is the units of a demand that never existed.) The demand E1
**additionally expects** in phase 2, in units:

    excess_expected_units = Σ_phase2 max(0, e1(h) − actual(h)) × window_λ0_rate × days(h)

`e1(h)` and `actual(h)` are the week's ratios to the window, `window_λ0_rate` the window's daily λ0
(character included: the true size of demand). This is **not a stock balance**: not units the simulation
sold or held, but the units of a demand the plan trusting the curve expected and that never existed. The
article has to say it so ("the curve said this many more units would sell, there was no demand").

**`week`** is the phase 2 week where the excess is largest (counted from launch); `weeks_above` the number
of weeks where the excess is positive, `phase2_weeks` the measured phase 2 weeks — if both are equal E1
never fell below the truth in phase 2.

**Filter and ranking** are kept apart: `scene_chart` is the measurement (every cell), `lesson_carriers`
the selection (E1 above the truth **and** at least one unit of excess expected demand: a cell that does not
carry the lesson cannot be the scene) and `sort_candidates` the presentation.

**The candidate list carries one cell per option and that cell is the option's LARGEST** (`sort_candidates`:
sort by the excess and `groupby("option_id").head(1)`). So that five different products stand on the
menu, not because they would be "five scales of the same scene": `e1_ratio` is fixed at option-wave level
(the curve is the group's curve), but `actual_ratio` is **cell-specific**, i.e. `excess` changes with the
store — 0.033 across the same option's 24 stores in the measured scene (round 1 review C1: an old note said
"the store only changes the scale", and its own measurement disproved it). So the candidate ranking is the
ranking of the option maxima and the gap between two consecutive candidates (0.001 in the measured one) can
stay far below the spread within an option; the report's SCENE section prints both.

**Order.** The chart is built over the (option, store, wave, category) cells in canonical (Turkish) order of
the ids and labels, and the candidates break ties by option and store id in that order (`ordering`).
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from markdown_calendar import source as markdown_source

from life_cycle_curve import game, metrics, ordering, referee
from life_cycle_curve import environment as environment_module

SUBCATEGORY = "Jumper"          # F4: AW24's heaviest subcategory and E1's most biased
CURVE_ARM = "E1"                # the scene is the current method's error
RATIO_DECIMALS = 3              # the report's ratio decimals
UNIT_DECIMALS = 1               # weekly excess expected units (the cell total is a whole number)
LAM0_DECIMALS = 1               # λ0 totals
MIN_UNITS = 1                   # a cell carrying the lesson: at least one unit of excess expected demand
PERCENTILES = (90, 95)          # pool percentiles (which end the scene is at)
SCENE_NAME = "scene.json"
VERSION = 1

COLUMNS = ("option_id", "name", "store_id", "store_name", "week", "e1_ratio", "actual_ratio",
           "excess_expected_units")
CHART_COLUMNS = ("option_id", "store_id", "wave", "week", "e1_ratio", "actual_ratio", "excess",
                 "excess_expected_units", "weeks_above", "phase2_weeks", "window_lam0",
                 "phase2_lam0", "window_days", "phase2_days")
WEEK_COLUMNS = ("week", "days", "lam0", "e1_ratio", "actual_ratio", "excess",
                "excess_expected_units")
ORDER = ["excess", "excess_expected_units", "option_id", "store_id"]
ORDER_ASCENDING = [False, False, True, True]
# The code that fixes the scene record (the report rejects a `scene.json` whose digest does not match):
# this module and `metrics`, which gives the phase weeks and the curve reading chain
CODE_FILES = (Path(__file__), Path(metrics.__file__))


def code_digest(files=CODE_FILES) -> str:
    """The digest of the code that fixes the scene (line ends normalised: Windows ↔ Unix the same digest)."""
    h = hashlib.sha256()
    for d in files:
        h.update(Path(d).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def _rnd(x: float, decimals: int = RATIO_DECIMALS) -> float:
    """Half up, in decimal arithmetic (the same rule as `report.rnd`)."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def _weekly(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A cell's (days, lam0, lam0_trend) arrays laid on the week axis (a missing week is zero)."""
    t = d.groupby("week").agg(days=("days", "max"), lam0=("lam0", "sum"),
                              lam0_trend=("lam0_trend", "sum"))
    n = int(t.index.max()) + 1
    days, lam0, trend = (np.zeros(n) for _ in range(3))
    h = t.index.to_numpy()
    days[h], lam0[h], trend[h] = t["days"].to_numpy(), t["lam0"].to_numpy(), t["lam0_trend"].to_numpy()
    return days, lam0, trend


def _span(span: tuple[int, int], n: int) -> np.ndarray:
    start, end = span
    h = np.arange(max(int(start), 0), min(int(end), n))
    return h


def _measure(d: pd.DataFrame, phases: metrics.Phases, c: np.ndarray) -> tuple[dict, pd.DataFrame] | None:
    """A cell's measurement: `(summary, weeks)`. **One code path**: both the chart row (`summary`) and the
    phase 2 weeks (`weeks`) come from here, so the printed weeks and the printed summary cannot drift apart.

    `d` the cell's rows (week × size), `phases` the season's phase weeks, `c` the curve array the cell
    sees. If there is no measured day in the window or in phase 2 (or the window rate is not positive)
    `None`: the ratio is undefined."""
    days, lam0, trend = _weekly(d)
    n = len(days)
    hp, h2 = _span(phases.window, n), _span(phases.phase2, n)
    gp, g2 = days[hp].sum(), days[h2].sum()
    if gp <= 0 or g2 <= 0:
        return None                       # no measured day in the window or in phase 2: no ratio
    window_rate = trend[hp].sum() / gp
    window_lam0_rate = lam0[hp].sum() / gp
    if window_rate <= 0:
        return None
    c_window = float(np.mean(c[np.clip(np.arange(*phases.window), 0, len(c) - 1)]))
    c_phase2 = float(np.mean(c[np.clip(np.arange(*phases.phase2), 0, len(c) - 1)]))
    e1_ratio = _rnd(c_phase2 / c_window)
    actual_ratio = _rnd((trend[h2].sum() / g2) / window_rate)
    open_ = h2[days[h2] > 0]
    e1_week = c[np.clip(open_, 0, len(c) - 1)] / c_window
    actual_week = (trend[open_] / days[open_]) / window_rate
    excess_week = e1_week - actual_week
    units_week = np.clip(excess_week, 0.0, None) * window_lam0_rate * days[open_]
    summary = {
        "week": int(open_[int(np.argmax(excess_week))]),
        "e1_ratio": e1_ratio, "actual_ratio": actual_ratio,
        "excess": _rnd(e1_ratio - actual_ratio),
        "excess_expected_units": int(_rnd(float(np.sum(units_week)), 0)),
        "weeks_above": int((excess_week > 0).sum()), "phase2_weeks": int(len(open_)),
        "window_lam0": _rnd(float(lam0[hp].sum()), LAM0_DECIMALS),
        "phase2_lam0": _rnd(float(lam0[h2].sum()), LAM0_DECIMALS),
        "window_days": float(gp), "phase2_days": float(g2)}
    weeks = pd.DataFrame({
        "week": [int(x) for x in open_],
        "days": [float(x) for x in days[open_]],
        "lam0": [_rnd(float(x), LAM0_DECIMALS) for x in lam0[open_]],
        "e1_ratio": [_rnd(float(x)) for x in e1_week],
        "actual_ratio": [_rnd(float(x)) for x in actual_week],
        # The week's excess is the gap of the two **printed** ratios (the same rule as the cell summary):
        # the row can be rebuilt by hand in the report
        "excess": [_rnd(_rnd(float(a)) - _rnd(float(b))) for a, b in zip(e1_week, actual_week)],
        "excess_expected_units": [_rnd(float(x), UNIT_DECIMALS) for x in units_week],
    }, columns=list(WEEK_COLUMNS))
    return summary, weeks


def _prepare(e: referee.Trend, curve: pd.DataFrame, sub: str,
             phases: dict | None) -> tuple[pd.DataFrame, dict, dict]:
    """`(the subcategory's rows, the curve chains, the phases)`."""
    season = e.info.get("season")
    if phases is None:
        if season not in metrics.PHASES:
            raise ValueError(f"phase weeks undefined: season {season!r}; give `phases`")
        phases = metrics.PHASES[season]
    k = e.table[e.table["subcategory"].astype(str) == sub].copy()
    for column in ("option_id", "store_id", "category"):
        k[column] = k[column].astype(str)
    return k, metrics._chains(curve), phases


def _cell_key(kv) -> tuple:
    """The canonical order of a chart cell `((option_id, store_id, wave, category), rows)`."""
    (option, store, wave, cat), _d = kv
    return (ordering.key("option_id", option), ordering.key("store_id", store), wave,
            ordering.key("category", cat))


def scene_chart(e: referee.Trend, curve: pd.DataFrame, sub: str = SUBCATEGORY,
                phases: dict | None = None) -> pd.DataFrame:
    """For every option × store cell of the `sub` subcategory the measurements of the module note.

    `e` a `referee.Trend` (the hidden truth's trend), `curve` an arm's curve table (`E1`). `phases`
    `{wave: metrics.Phases}`; without it the season's built-in table. No filter is applied: a cell that does
    not carry the lesson is in the chart too (`lesson_carriers` selects)."""
    k, chain, phases = _prepare(e, curve, sub, phases)
    rows = []
    for (option, store, wave, cat), d in sorted(k.groupby(["option_id", "store_id", "wave", "category"],
                                                          sort=True), key=_cell_key):
        wave = int(wave)
        if wave not in phases:
            raise ValueError(f"phase undefined: wave {wave} (defined: {sorted(phases)})")
        measured = _measure(d, phases[wave], metrics._read(chain, sub, cat, wave))
        if measured is None:
            continue
        rows.append({"option_id": option, "store_id": store, "wave": wave, **measured[0]})
    return pd.DataFrame(rows, columns=list(CHART_COLUMNS))


def cell_weeks(e: referee.Trend, curve: pd.DataFrame, option_id: str, store_id: str,
               wave: int, sub: str = SUBCATEGORY, phases: dict | None = None) -> pd.DataFrame:
    """A cell's phase 2 weeks (`WEEK_COLUMNS`), from the **same** computation that makes the chart
    (`_measure`).

    The weekly ratios are relative to the window (`e1_ratio` = the curve's week ÷ the curve's window mean,
    `actual_ratio` = the week's daily trend ÷ the window's daily trend) and are given at their printed three
    decimals; `excess` comes from the two printed ratios. The weekly `excess_expected_units` is the part of
    the cell's total falling to that week (a negative week counts as zero)."""
    k, chain, phases = _prepare(e, curve, sub, phases)
    d = k[(k["option_id"] == str(option_id)) & (k["store_id"] == str(store_id))
          & (k["wave"].astype(int) == int(wave))]
    if d.empty:
        raise ValueError(f"no cell: {option_id} × {store_id} wave {wave} ({sub})")
    if int(wave) not in phases:
        raise ValueError(f"phase undefined: wave {wave} (defined: {sorted(phases)})")
    cat = str(d["category"].iloc[0])
    measured = _measure(d, phases[int(wave)], metrics._read(chain, sub, cat, int(wave)))
    if measured is None:
        raise ValueError(f"the cell's ratio is undefined: {option_id} × {store_id} wave {wave}")
    return measured[1]


def lesson_carriers(chart: pd.DataFrame) -> pd.DataFrame:
    """The cells that carry the lesson: E1 **above** the truth (`excess > 0`) **and** at least one unit of
    excess expected demand. Both are needed: a cell with the opposite sign does not tell the scene's lesson,
    a cell with no units has nothing to tell."""
    return chart[(chart["excess"] > 0) & (chart["excess_expected_units"] >= MIN_UNITS)].copy()


def sort_candidates(chart: pd.DataFrame, one_option: bool = True) -> pd.DataFrame:
    """`excess` from large to small, on a tie the larger excess expected units first (then the ids, so the
    order is fixed; in canonical id order). With `one_option` only the first cell per option stays (module
    note)."""
    s = ordering.sort_frame(chart, [ORDER[0], ORDER[1], (ORDER[2], "option_id"), (ORDER[3], "store_id")],
                            ascending=ORDER_ASCENDING)
    if one_option:
        s = s.groupby("option_id", sort=False).head(1)
    return s.reset_index(drop=True)


def e1_curve(path: int = 0, season: str = "AW24", setup=None) -> pd.DataFrame:
    """The **cached** curve of the `CURVE_ARM` arm for this (path, season) (the same bytes as the
    measurement)."""
    setup = setup or environment_module.setup()
    return game.get_curves(int(path), season, [CURVE_ARM], setup)[CURVE_ARM]


def _names(options, stores) -> tuple[dict, dict]:
    """Option and store names from the published master data. The option name is `model_name` + `colour`
    (option = model × colour; `product.name` is at size level), the store name `store.name`. The master
    data does not depend on the path."""
    con = markdown_source.connect()
    try:
        u = con.execute(
            "select option_id::varchar as o, any_value(model_name)::varchar || ' ' || "
            "any_value(colour)::varchar as name from product where option_id in ? group by 1",
            [list(options)]).df()
        m = con.execute("select store_id::varchar as m, name::varchar as name from store "
                        "where store_id in ?", [list(stores)]).df()
    finally:
        con.close()
    return dict(zip(u["o"], u["name"])), dict(zip(m["m"], m["name"]))


def scene_candidates(path: int = 0, season: str = "AW24", n: int = 5, e: referee.Trend | None = None,
                     curve: pd.DataFrame | None = None) -> pd.DataFrame:
    """The candidate list the controller picks the scene from (K10): the option × store cells of the `sub`
    category where the E1 curve stays furthest above the truth, one cell per option.

    The columns are `COLUMNS`; `e1_ratio` and `actual_ratio` are given at their printed three decimals, so
    the ranking (`excess = e1_ratio − actual_ratio`) can be rebuilt from the list's own columns. If `e` and
    `curve` are given they are not read again (`scene_record` reads both once)."""
    e = referee.trend(int(path), season) if e is None else e
    curve = e1_curve(path, season) if curve is None else curve
    eligible = lesson_carriers(scene_chart(e, curve))
    d = sort_candidates(eligible).head(int(n)).copy()
    option_names, store_names = _names(ordering.sort_values(d["option_id"], "option_id"),
                                       ordering.sort_values(d["store_id"], "store_id"))
    d["name"] = [option_names.get(x, x) for x in d["option_id"]]
    d["store_name"] = [store_names.get(x, x) for x in d["store_id"]]
    return d[list(COLUMNS)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# The scene record (`output/scene.json`): the input of the report's SCENE section
# ---------------------------------------------------------------------------


def _percentile(ordered: list[float], q: float) -> tuple[float, dict]:
    """The **default** definition of `numpy.percentile` (linear interpolation on the sorted array), with the
    two neighbouring order statistics: `pos = (n − 1) · q ÷ 100`, `p = lower + weight · (upper − lower)`.

    It computes the definition itself (a test checks it gives the same result as `numpy.percentile`) and
    writes the neighbours into the record: the percentile can be rebuilt in the report a second way (by
    arithmetic from the printed neighbours), i.e. the printed number can be defended by a conservation
    check."""
    n = len(ordered)
    if n == 0:
        raise ValueError("empty array: the percentile is undefined")
    pos = (n - 1) * float(q) / 100.0
    i = int(math.floor(pos))
    weight = pos - i
    a, b = ordered[i], ordered[min(i + 1, n - 1)]
    return a + weight * (b - a), {"lower": a, "upper": b, "weight": weight, "rank": i + 1}


def _summary(d: pd.DataFrame) -> dict:
    """The counts of a cell set and the spread of `excess` / `excess_expected_units`. The median of an
    **even** number of cells is the mean of the two middle values (`statistics.median`).

    `min_e1` / `max_e1` are measured too: `e1_ratio` is at option-wave level (the curve is the group's
    curve), i.e. it must be **the same** across an option's cells — that sentence of the report rests on a
    conservation check. The number of cells **equal** to the ends is counted too (`max_excess_cells` and its
    siblings): a sentence printing a tie as a strict maximum would be wrong (round 1 review, m1)."""
    f = [float(x) for x in d["excess"]]
    a = [float(x) for x in d["excess_expected_units"]]
    e1 = [float(x) for x in d["e1_ratio"]]
    summary = {"cells": int(len(d)), "options": int(d["option_id"].nunique()),
               "stores": int(d["store_id"].nunique()),
               # The number of cells the filter drops: so the report can print that the pool really is
               # unfiltered (a cell not carrying the lesson counts in the measurement too)
               "excess_not_positive": int(sum(1 for x in f if x <= 0)),
               "units_below_min": int(sum(1 for x in a if x < MIN_UNITS)),
               "min_e1": min(e1), "max_e1": max(e1)}
    for field, values in (("excess", f), ("units", a)):
        summary[f"min_{field}"], summary[f"max_{field}"] = min(values), max(values)
        summary[f"median_{field}"] = float(statistics.median(values))
        summary[f"min_{field}_cells"] = int(sum(1 for x in values if x == min(values)))
        summary[f"max_{field}_cells"] = int(sum(1 for x in values if x == max(values)))
    return summary


def location(chart: pd.DataFrame, scene: dict) -> dict:
    """The scene's place in the **pool**: the whole subcategory, the wave breakdown and the stores of the
    scene's option. The pool is the unfiltered chart (a cell that does not carry the lesson counts too):
    the answer to "did you pick a freak cell" comes from the whole measurement, not from the list the pick
    was made from."""
    if chart.empty:
        raise ValueError("the chart is empty: the location cannot be measured")
    pool = _summary(chart)
    ordered = sorted(float(x) for x in chart["excess"])
    pool["percentile"], pool["percentile_neighbours"], pool["percentile_at_or_above"] = {}, {}, {}
    for q in PERCENTILES:
        p, neighbours = _percentile(ordered, q)
        pool["percentile"][str(q)] = p
        pool["percentile_neighbours"][str(q)] = neighbours
        pool["percentile_at_or_above"][str(q)] = int(sum(1 for x in ordered if x >= p))
    chosen = chart[chart["option_id"].astype(str) == str(scene["option_id"])]
    return {"pool": pool,
            "waves": [{"wave": int(wave), **_summary(x)}
                      for wave, x in chart.groupby("wave", sort=True)],
            "option": {"option_id": str(scene["option_id"]), **_summary(chosen)}}


def _scene_row(chart: pd.DataFrame, head) -> pd.Series:
    """The chart row of the candidate list's head (option × store must be a single row)."""
    sel = chart[(chart["option_id"].astype(str) == str(head["option_id"]))
                & (chart["store_id"].astype(str) == str(head["store_id"]))]
    if len(sel) != 1:
        raise ValueError(f"the scene cell is not unique in the chart ({len(sel)} rows): "
                         f"{head['option_id']} × {head['store_id']}")
    return sel.iloc[0]


def record(candidates: pd.DataFrame, chart: pd.DataFrame, weeks: pd.DataFrame, *, path: int,
           season: str, phases: metrics.Phases, sub: str = SUBCATEGORY, scale: str = "full") -> dict:
    """The content of `output/scene.json`; pure (built from the three tables given, reads no data).

    `candidates` the output of `scene_candidates` (the scene is the **first** row), `chart` the unfiltered
    chart, `weeks` the scene's `cell_weeks` table. The `scene` block is **a second reading** of the same
    cell's chart row (not a derivation: which cell it is comes from `candidates[0]`, module note); the
    report checks that the two copies agree inside the record."""
    if candidates.empty:
        raise ValueError("the candidate list is empty: no scene")
    head = candidates.iloc[0]
    h = _scene_row(chart, head)
    scene = {"option_id": str(head["option_id"]), "name": str(head["name"]),
             "store_id": str(head["store_id"]), "store_name": str(head["store_name"]),
             "wave": int(h["wave"]),
             "window_range": [int(phases.window[0]), int(phases.window[1])],
             "phase2_range": [int(phases.phase2[0]), int(phases.phase2[1])]}
    for name in ("week", "weeks_above", "phase2_weeks", "excess_expected_units"):
        scene[name] = int(h[name])
    for name in ("e1_ratio", "actual_ratio", "excess", "window_lam0", "phase2_lam0", "window_days",
                 "phase2_days"):
        scene[name] = float(h[name])
    return {"version": VERSION, "code": code_digest(), "scale": str(scale), "path": int(path),
            "season": str(season), "subcategory": str(sub), "curve_arm": CURVE_ARM,
            "scene": scene,
            "candidates": [{"option_id": str(r["option_id"]), "name": str(r["name"]),
                            "store_id": str(r["store_id"]), "store_name": str(r["store_name"]),
                            "week": int(r["week"]), "e1_ratio": float(r["e1_ratio"]),
                            "actual_ratio": float(r["actual_ratio"]),
                            "excess_expected_units": int(r["excess_expected_units"])}
                           for _i, r in candidates.iterrows()],
            "weeks": [{name: (int(r[name]) if name == "week" else float(r[name]))
                       for name in WEEK_COLUMNS} for _i, r in weeks.iterrows()],
            "location": location(chart, scene)}


def scene_record(path: int = 0, season: str = "AW24", n: int = 5, setup=None) -> dict:
    """A scene record from the real measurement: the hidden truth's trend (`referee.trend`, cached) and E1's
    **cached** curve are read, the candidate list and the chart are built from the same two tables."""
    setup = setup or environment_module.setup()
    e = referee.trend(int(path), season, setup)
    curve = e1_curve(path, season, setup)
    chart = scene_chart(e, curve)
    candidates = scene_candidates(path, season, n, e=e, curve=curve)
    head = candidates.iloc[0]
    wave = int(_scene_row(chart, head)["wave"])
    weeks = cell_weeks(e, curve, head["option_id"], head["store_id"], wave)
    return record(candidates, chart, weeks, path=path, season=season,
                  phases=metrics.PHASES[season][wave], scale=setup.scale)


def write(setup=None, path: int = 0, season: str = "AW24", n: int = 5) -> Path:
    """Writes the scene record to `output/scene.json` (first a temporary file, then a replace: no
    half-written file stays where the report reads) and returns its path."""
    setup = setup or environment_module.setup()
    k = scene_record(path=path, season=season, n=n, setup=setup)
    target = Path(setup.output) / SCENE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.writing")
    temp.write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, target)
    return target


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m life_cycle_curve.story",
                                description="output/scene.json: the story's scene and its place in the pool")
    p.add_argument("--path", type=int, default=0)
    p.add_argument("--season", default="AW24")
    p.add_argument("--candidates", type=int, default=5, help="the length of the candidate list")
    a = p.parse_args(argv)
    target = write(path=a.path, season=a.season, n=a.candidates)
    k = json.loads(target.read_text(encoding="utf-8"))
    scene = k["scene"]
    print(f"{target} written: {scene['option_id']} ({scene['name']}) × {scene['store_id']} "
          f"({scene['store_name']}), wave {scene['wave']}, E1 {scene['e1_ratio']:.3f} ↔ actual "
          f"{scene['actual_ratio']:.3f}, excess expected units {scene['excess_expected_units']}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
