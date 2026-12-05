"""The game: injects the curve into Markdown calendar's `opt` arm, runs the accuracy and the money grids
(spec K5, K6, §4; Ruling R5).

    ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.game accuracy   # no simulation: curve + referee + metric
    ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.game money      # FULL: 55 runs (~4–5 h), in the background
    ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.game all        # accuracy, then money
    ... --path P --season S --arm E1 --arm E3 --scale SMALL

On the measurement side (`tests/test_leak.py` `MEASURE_MODULES`): it reads `referee`, the decision modules
cannot import it.

**Injection.** `CurvePath` wraps Markdown calendar's `game.GamePath` and changes only `learnt(season)`:
`dataclasses.replace(lt, life_cycle=curves[season])`. No other behaviour changes (`test_game.py`). The run
key separates this **by itself**: `simulation.prepare` puts `policies=identities` into the key, Markdown
calendar's `policy.Optimisation.parameters()` carries `learnt: Learnt.identity()` and `identity()` is the
content digest of every field (`life_cycle` included, as CSV). Verified, not assumed:
`test_injected_curve_changes_the_key` checks both directions (it differs / it stays the same on the same
curve). `policy.Rule.parameters()` carries no `learnt`, so the key of the `rule` control arm **does not
change** when the curve changes (K5/F5; `test_rule_control_does_not_see_the_curve`).

**The money grid** (`grid_list`, `money_grid`; R5). Per path: the path's Lumoda run, then per season one
`opt` run with the curve of each of `MONEY_ARMS` (E1, E2a, E2b, E3) and one `rule` control. In all
5 × (1 + 2 × 5) = 55 FULL runs. Names: Lumoda `lumoda` / `p<p>_lumoda`, a curve arm `<E>_opt_<season>` /
`p<p>_<E>_opt_<season>`, the control `rule_<season>` / `p<p>_rule_<season>` (Markdown calendar's name: the
same α is the same run, and the key is the same too). The run and the measurement with Markdown calendar's
`run_one`; the record `output/game.json`, the progress `output/progress.jsonl`.

**The curve inputs once per path** (`path_input`). Path p > 0's (and SMALL path 0's) record table, exposure
and base learning are read from the published form of that path's Lumoda run; building that form takes
minutes (in FULL the process peaks at ~13 GB). So the connection is opened **once** per path: the two
seasons' record tables, exposures and `Learnt` are taken together (`CurvePath.give_learning`) and a path's
four curve arms run with **one** `CurvePath` (`choose_arm`). The only thing that depends on the curve is
`learnt`; `lumoda`, `schedule`, `oracle_input`, `test_idx` are untouched when the arm changes (tested).

**The curve cache** `output/curves/<arm>_<season>_p<path>_<key>.parquet`. The injected curve is written to
disk and a second run injects **the same bytes**: `exposure` comes from DuckDB's parallel float sum, so it
wobbles by 1 ULP and E2b's curve would change the run key because of it (details and measurement in the
section note below). The key: the code digest of the curve side, the path's Lumoda key (v4 fingerprint +
library versions + Markdown calendar's simulation code), the scale, the path, the season, the arm and the
E2a options.

**The accuracy grid** (`accuracy_grid`; needs no simulation). 2 seasons × 5 paths × `ACCURACY_ARMS`: the
five arms (E0, E1, E2a, E2b, E3), the two ablations (R2: `E2b_diff`, `E2b_level`) and E2a's `{2,4} ×
{200,50}` sweep (R3) side by side; **the defaults do not change**, the sweep is only reported. The true curve
is computed once per (path, season) and given to every arm with `actual=` (it is heavy). `decompose` is the
truth's make-up and does not depend on the arm (G6 tested), so it runs once per (path, season). Output: a
flat table (`pd.DataFrame`, also `output/game.json`'s `accuracy.rows`) and the breakdowns
(`accuracy.detail`).

**Calibration.** Markdown calendar's run cache is not on this machine (R11), nor is a `calibration.json`
to take over: `ensure_calibration` runs Markdown calendar's `game.calibrate` into **this case's** `output`
before the grid (18 runs, ~45 min). Nothing is written to Markdown calendar's `output/`.

**No two processes write to the same cache** (Markdown calendar README's warning): every run of `game`
deletes the `.writing-*` leftovers in the cache. The accuracy grid runs no simulation but on path p > 0 it
needs the path's Lumoda run; while the money grid runs, do not start a second `game` process with the same
`output`.

**Order.** `_window_weight` sums the groups in the canonical order of their labels (`metrics._group_key`),
as the Turkish code sums them in sorted label order.
"""

import argparse
import dataclasses
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import game as ia_game
from markdown_calendar import game as md_game
from markdown_calendar import learning, simulation
from markdown_calendar import metrics as md_metrics

from life_cycle_curve import constants, curve, datatypes, exposure, metrics, ordering, referee
from life_cycle_curve import environment as environment_module
from life_cycle_curve import records as records_module

LOG = logging.getLogger(__name__)

# E2a's stratification parameters are an ablation, not a setting (R3): the default cell (4, 200)
E2A_SWEEP = ((2, 200), (4, 200), (2, 50), (4, 50))


def sweep_label(bin_count: int, threshold: int) -> str:
    """The arm label of an E2a sweep cell: `E2a_b4_t200` (bins, threshold)."""
    return f"E2a_b{int(bin_count)}_t{int(threshold)}"


# The accuracy grid's arms: the five arms, the two ablations (R2), the E2a sweep (R3)
ACCURACY_ARMS = (constants.ARMS + curve.ABLATIONS
                 + tuple(sweep_label(d, e) for d, e in E2A_SWEEP))


def resolve_arm(name: str) -> tuple[str, dict]:
    """Resolves an accuracy arm's label into (the `curve.build` name, the options); `E3` comes back under
    its own name (it is made in `referee.e3_oracle`)."""
    if name in constants.ARMS or name in curve.ABLATIONS:
        return name, {}
    for d, e in E2A_SWEEP:
        if name == sweep_label(d, e):
            return "E2a", {"bin_count": d, "threshold": e}
    raise ValueError(f"unknown accuracy arm {name!r}; arms: {ACCURACY_ARMS}")


# ---------------------------------------------------------------------------
# Names and the grid
# ---------------------------------------------------------------------------


def run_name(path: int, arm: str, season: str | None = None, curve_name: str | None = None) -> str:
    """The run's name (module note). A run that sees no curve carries Markdown calendar's name (`lumoda`,
    `rule_AW24`): the same α is the same run, and the key is the same too. A curve arm carries a name:
    `E1_opt_AW24`."""
    if curve_name is None:
        return md_game.run_name(path, arm, season)
    if arm != constants.CONSUMER:
        raise ValueError(f"only the {constants.CONSUMER!r} arm consumes the curve (K5): {arm!r}")
    if curve_name not in constants.ARMS:
        raise ValueError(f"the curve arm must be one of {constants.ARMS}: {curve_name!r}")
    name = md_game.run_name(path, arm, season)
    return f"{curve_name}_{name}" if int(path) == 0 else f"p{int(path)}_{curve_name}_{name.split('_', 1)[1]}"


@dataclass(frozen=True)
class MoneyRun:
    """A run of the money grid: Markdown calendar's run spec and (if any) the injected curve arm.
    `curve is None`: the run never consumes the curve (Lumoda, the `rule` control)."""

    spec: md_game.RunSpec
    curve: str | None = None


def grid_list(paths=constants.PATHS, seasons=constants.TEST_SEASONS,
              arms=constants.MONEY_ARMS, control: bool = True) -> list[MoneyRun]:
    """The money grid's runs, grouped by path (module note): per path Lumoda, then season × (curve arms +
    the `rule` control)."""
    paths, seasons, arms = tuple(paths), tuple(seasons), tuple(arms)
    for p in paths:
        if int(p) not in constants.PATHS:
            raise ValueError(f"the path must be one of {constants.PATHS}: {p!r}")
    for s in seasons:
        if s not in constants.TEST_SEASONS:
            raise ValueError(f"the season must be one of {constants.TEST_SEASONS}: {s!r}")
    for k in arms:
        if k not in constants.MONEY_ARMS:
            raise ValueError(f"the arm must be one of {constants.MONEY_ARMS} (E0 is not a money arm): {k!r}")
    out = []
    for path in paths:
        path = int(path)
        out.append(MoneyRun(md_game.RunSpec(run_name(path, md_game.LUMODA), path, md_game.LUMODA, None)))
        for season in seasons:
            for arm in arms:
                name = run_name(path, constants.CONSUMER, season, arm)
                out.append(MoneyRun(md_game.RunSpec(name, path, constants.CONSUMER, season), arm))
            if control:
                name = run_name(path, constants.CONTROL, season)
                out.append(MoneyRun(md_game.RunSpec(name, path, constants.CONTROL, season)))
    return out


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------


class CurvePath(md_game.GamePath):
    """Markdown calendar's `GamePath` with `Learnt.life_cycle` injected (module note).

    `curve_name` the arm's label (in the run name and the record), `curves` season → curve table (the
    `Learnt.life_cycle` schema). If `base_learnt` is given the parent's learning step never runs
    (`path_input` already did that learning; the value is identical, `Learnt.identity()` is a content
    digest).

    One instance runs all the curve arms of a path (`choose_arm`): the expensive work that does not depend
    on the curve (the Lumoda run, the RPT schedule, the oracle input, the world) is done once per path. The
    only thing that depends on the curve is `learnt`, so changing the arm is safe
    (`test_choose_arm_changes_only_the_learnt`).
    """

    def __init__(self, path: int, setup: md_game.Setup, curve_name: str,
                 curves: dict[str, pd.DataFrame], oracle_cache: dict | None = None,
                 base_learnt: dict[str, learning.Learnt] | None = None):
        super().__init__(path, setup, oracle_cache)
        self._base = dict(base_learnt or {})
        self.choose_arm(curve_name, curves)

    def choose_arm(self, curve_name: str, curves: dict[str, pd.DataFrame]) -> "CurvePath":
        """Changes the injected arm and returns itself (for chaining)."""
        self.curve_name = str(curve_name)
        self.curves = dict(curves)
        return self

    def give_learning(self, learnt: dict[str, learning.Learnt]) -> "CurvePath":
        """Gives the base learning from outside (`path_input`); an empty dict leaves it to the parent."""
        self._base = dict(learnt)
        return self

    def curve_identity(self, season: str) -> str:
        """The injected curve's content identity (the source of the `learnt` identity in the run key)."""
        return self.learnt(season).identity()

    def learnt(self, season: str) -> learning.Learnt:
        # The curve check before the learning: if it is missing the expensive learning step is never entered
        if season not in self.curves:
            raise KeyError(f"the {season} curve of the arm {self.curve_name!r} was not given: the injection "
                           f"would be half done and the run would silently run with the base curve")
        lt = self._base.get(season)
        if lt is None:
            lt = super().learnt(season)
        return dataclasses.replace(lt, life_cycle=self.curves[season])


def run_key(P: md_game.GamePath, spec: md_game.RunSpec, cal: dict | None) -> str:
    """The run's key, **without running** (`simulation.prepare`); the same way for `GamePath` and
    `CurvePath`.

    The case's safety tool: the whole money measurement rests on "two different curves = two different
    runs", and this is the only way to test that without running (`test_game.py`'s key tests). The key
    holds the run's **name** too, so two arms having different keys does not on its own show that the
    injection works: the same name + a different curve must be compared."""
    return simulation.prepare(**P._run_arguments(spec, cal)).key


# ---------------------------------------------------------------------------
# Curve inputs (one connection per path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathInput:
    """A path's curve inputs: season → record table (`Records`, the `Learnt` inside) and exposure. The
    published connection is opened **once** per path (module note)."""

    path: int
    season_records: dict
    exposures: dict

    @property
    def season_learnt(self) -> dict:
        return {s: k.learnt for s, k in self.season_records.items()}

    def info(self) -> dict:
        return {s: {"record_rows": int(len(k.records)), "raw_rows": int(len(k.raw)),
                    "cells": int(k.records["cell"].nunique()), "learnt": k.learnt.identity(),
                    "exposure_nan_share": float(self.exposures[s]["exposure"].isna().mean()),
                    "exposure_mean": float(self.exposures[s]["exposure"].mean())}
                for s, k in self.season_records.items()}


def path_input(path: int, seasons=constants.TEST_SEASONS, setup: md_game.Setup | None = None,
               P: md_game.GamePath | None = None) -> PathInput:
    """The path's record tables, `Learnt`s and exposures, on **one** published connection.

    If `P` is given its Lumoda run is used (read once per path)."""
    setup = setup or environment_module.setup()
    P = P if P is not None else md_game.GamePath(int(path), setup)
    records, exposures = {}, {}
    with tempfile.TemporaryDirectory(prefix="life_cycle_curve_game_") as temp:
        t0 = time.perf_counter()
        con, identity = P._connection(Path(temp))
        try:
            if identity is None:
                identity = learning.find_source_identity(con)
            for season in seasons:
                k = records_module.build_records(con, int(path), season, setup.learning, identity)
                records[season] = k
                exposures[season] = exposure.exposure_table(con, k.records, k.end)
                gc.collect()
        finally:
            con.close()
            gc.collect()
    ia_game._progress(f"p{int(path)}_input", time.perf_counter() - t0, False, setup.progress_path,
                      source=P.source_name, seasons=list(seasons))
    return PathInput(int(path), records, exposures)


# ---------------------------------------------------------------------------
# The curve cache
# ---------------------------------------------------------------------------
#
# **Why there is a curve cache** (a measured problem). `exposure` comes from DuckDB's **parallel** float
# sum and the summation order changes from run to run: computed twice from the same data, a small part of
# the rows comes out 1 ULP apart (measured: 3.33e-16; 218 of 11,652 rows in SMALL path 0 AW24). E1 is
# immune (a pandas sum), E2a is immune too (it bins the exposure), but **E2b** uses the exposure as a
# continuous variable and its curve wobbles by 4.44e-16. `Learnt.identity()` is a bit-level content digest,
# so this wobble changes the **run key**: measured, in the second pass of the SMALL money grid 7 of the 10
# E2b runs did not come from the cache and were simulated again (the contributions came out exactly the
# same — what wobbles is not the result, only the key).
#
# The fix is the pattern used all over the case: the curve is written to a cache keyed by the code digest
# + the source, and a second pass injects **the same bytes**. A grid stopped half way thus resumes in every
# arm, and the input (record table + exposure), ~8 min per path, is never built. Rounding the curve was
# considered and dropped: the chance of the 1 ULP noise landing on a rounding edge is not negligible over
# the grid (tens in hundreds of thousands of values), and fixing the key without changing the measurement
# at all is exactly what a cache does.


# The case modules that fix the curve (the digest list is kept complete by a test)
CURVE_MODULES = (constants, datatypes, ordering, records_module, exposure, curve, referee)


def curve_code_digest(modules=CURVE_MODULES) -> str:
    """The digest of the code that makes the curve: the case's curve side (`CURVE_MODULES`) and Markdown
    calendar's learning code (`learning._code_digest`; E1 is its product)."""
    h = hashlib.sha256()
    for m in modules:
        h.update(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(learning._code_digest().encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


def _source_key(path: int, setup: md_game.Setup) -> str:
    """The key of the path's Lumoda run, **without running**: it carries the v4 fingerprint, the library
    versions, Markdown calendar's simulation code and the path. This is the source side of the curve cache
    (even if on FULL path 0 the learning comes from the published file, this key carries the same
    fingerprint: it may invalidate too much, never too little)."""
    h = simulation.prepare(simulation.lumoda_name(int(path)), None, int(path), setup.scale,
                           parameters={}, rpt_schedule=None, n_days=setup.n_days)
    return h.key[:16]


def _cache_options(options: dict) -> dict:
    """An option equal to its default does not enter the cache key's **digest**: the sweep's (4, 200) cell
    is the default E2a itself, the same curve, it must get the same digest.

    Note: the file **name** carries `name` too (`curve_path`), so even though `E2a` and `E2a_b4_t200` get
    the same digest they are two separate files and for a fresh (path, season) E2a is computed twice. Left
    so on purpose: changing the file name scheme would invalidate the 40 curves in the cache (~2 h). The
    digest equality still means something — it fixes in the code itself that the two are the same curve, and
    breaks in a test if `curve.e2a_stratified`'s defaults drift from `constants`'."""
    default = {"bin_count": constants.EXPOSURE_BINS, "threshold": constants.EXPOSURE_THRESHOLD}
    return {a: v for a, v in options.items() if default.get(a) != v}


def curve_path(path: int, season: str, name: str, setup: md_game.Setup, source: str) -> Path:
    """The curve's cache file: `output/curves/<arm>_<season>_p<path>_<key>.parquet`."""
    maker, options = resolve_arm(name)
    content = json.dumps({"code": curve_code_digest(), "source": source, "scale": setup.scale,
                          "path": int(path), "season": season, "arm": maker,
                          "options": _cache_options(options)},
                         sort_keys=True)
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return Path(setup.output) / "curves" / f"{name}_{season}_p{int(path)}_{digest}.parquet"


def curve_info(t: pd.DataFrame) -> dict:
    """The reportable numbers of a curve table: `DataFrame.attrs` in a form writable to JSON (and to the
    parquet's `PANDAS_ATTRS` field). Dict keys are turned into text, because the key of `curve`'s
    `exposure_coefficient` can be a week or a (group, week) tuple and parquet cannot write `attrs` with tuple
    keys (measured: `TypeError: keys must be str, int, float, bool or None`). A freshly computed curve is
    brought to this form too (`_plain_attrs`) so that it equals the one read from the cache exactly."""
    def flat(v):
        if isinstance(v, dict):
            return {str(a): flat(x) for a, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [flat(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    return {str(a): flat(v) for a, v in t.attrs.items()}


def _plain_attrs(t: pd.DataFrame) -> pd.DataFrame:
    """The curve table with its `attrs` in a form writable to JSON (module note)."""
    u = t.copy()
    u.attrs = curve_info(t)
    return u


def _write_curve(t: pd.DataFrame, y: Path) -> None:
    """First to a temporary file, then by replacing (no half-written file stays in the cache)."""
    y.parent.mkdir(parents=True, exist_ok=True)
    temp = y.with_name(f".{y.name}.{os.getpid()}.writing")
    t.to_parquet(temp, index=False)
    os.replace(temp, y)


def _read_curve(y: Path) -> pd.DataFrame | None:
    if not y.exists():
        return None
    try:
        return pd.read_parquet(y)
    except (OSError, ValueError):
        return None                     # a broken or half-written file: computed again


def curves_cached(path: int, seasons, arms, setup: md_game.Setup) -> bool:
    """Are all (season, arm) curves of this path in the cache. Only the **accuracy** grid can skip the input
    with this; the money grid cannot, because the `opt` arm also needs the fields of `Learnt` other than
    `life_cycle` (ε̂, weekday, size share, salvage, returns) and those come from the learning."""
    source = _source_key(path, setup)
    return all(curve_path(path, s, name, setup, source).exists() for s in seasons for name in arms)


def get_curves(path: int, season: str, arms, setup: md_game.Setup | None = None,
               given: PathInput | None = None) -> dict[str, pd.DataFrame]:
    """The curves of the `arms` labels; **cached** (module note). `E3` from the referee (the hidden truth's
    trend), the others from published data. If an arm is not in the cache the input is built (if not
    `given`; it opens a connection, minutes); if all are cached **no** connection is opened."""
    arms = tuple(arms)
    setup = setup or environment_module.setup()
    source = _source_key(path, setup)
    paths = {name: curve_path(path, season, name, setup, source) for name in arms}
    out = {name: t for name, y in paths.items() if (t := _read_curve(y)) is not None}
    missing = [name for name in arms if name not in out]
    if given is None and any(name != "E3" for name in missing):
        given = path_input(path, (season,), setup)
    for name in missing:
        if name == "E3":
            out[name] = referee.e3_oracle(int(path), season, setup)
        else:
            maker, options = resolve_arm(name)
            out[name] = curve.build(maker, given.season_records[season], given.exposures[season], **options)
        out[name] = _plain_attrs(out[name])          # a fresh curve equals the one read from the cache too
        _write_curve(out[name], paths[name])
    return {name: out[name] for name in arms}


def get_trend(path: int, season: str, setup: md_game.Setup | None = None) -> referee.Trend:
    """The truth's trend (`referee.trend`); the one door the tests can fake."""
    return referee.trend(int(path), season, setup)


# ---------------------------------------------------------------------------
# The accuracy grid
# ---------------------------------------------------------------------------


def _curve_length(t: pd.DataFrame) -> dict:
    """The last-week spread of the curve over its subcategory × wave groups (a carried finding:
    `referee.true_curve` cuts the curve at the first missing link, Markdown calendar fills up to `length`
    with 1.0; `learning.life_cycle_rate` clamps a short curve's tail to the last value)."""
    sub = t[t["level"] == "subcategory"]
    if sub.empty:
        return {"last_week_min": None, "last_week_median": None, "last_week_max": None,
                "curve_group_count": 0}
    last = sub.groupby(["group", "wave"])["week"].max()
    return {"last_week_min": int(last.min()), "last_week_median": float(last.median()),
            "last_week_max": int(last.max()), "curve_group_count": int(len(last))}


def _window_weight(e: referee.Trend, phases: dict) -> dict:
    """How much λ0 the phase/window rule sees in the real data. A carried finding: the rule was derived from
    the diagnosis note's AW24 decision day and applied to SS25 **without being measured**; the shares here
    measure it. `empty_window` is the number of groups with no demand at all in the window (such a group
    does not enter the pooled ratio, `metrics._pooled_ratio`)."""
    weights = sorted(metrics._weights(e).items(), key=lambda kv: metrics._group_key(kv[0]))
    total = sum(float(w.sum()) for _k, w in weights)
    out = {"group_count": len(weights), "lam0": total, "empty_window": 0, "last_week_max": 0}
    for field in ("window", "phase1", "phase2"):
        share = 0.0
        for (_sub, _cat, wave), w in weights:
            a, b = getattr(phases[wave], field)
            share += float(w[max(a, 0):b].sum())
        out[f"{field}_share"] = share / total if total > 0 else None
    for (_sub, _cat, wave), w in weights:
        a, b = phases[wave].window
        out["empty_window"] += int(float(w[max(a, 0):b].sum()) <= 0)
        out["last_week_max"] = max(out["last_week_max"], len(w) - 1)
    return out


def _accuracy_row(path: int, season: str, name: str, d: dict, t: pd.DataFrame) -> dict:
    """An arm's flat table row (the breakdowns of `accuracy` go to `detail`)."""
    maker, options = resolve_arm(name)
    return {"path": int(path), "season": season, "arm": name, "base_arm": maker,
            "bin_count": options.get("bin_count"), "threshold": options.get("threshold"),
            "wape": d["wape"], "symmetric_wape": d["symmetric_wape"],
            "phase1_forecast": d["phase1_window"]["forecast"], "phase1_actual": d["phase1_window"]["actual"],
            "phase2_forecast": d["phase2_window"]["forecast"], "phase2_actual": d["phase2_window"]["actual"],
            "bias_phase1": d["trend_bias"]["phase1"], "bias_phase2": d["trend_bias"]["phase2"],
            "tail_n": d["tail"]["n"], "tail_median": d["tail"].get("median"),
            "tail_mean_abs": d["tail"].get("mean_abs"),
            "coverage": d["coverage"]["measured_weight_share"], "lam0": d["lam0"], **_curve_length(t)}


def accuracy_grid(paths=constants.PATHS, seasons=constants.TEST_SEASONS,
                  arms=ACCURACY_ARMS, setup: md_game.Setup | None = None) -> pd.DataFrame:
    """The accuracy grid (module note): it runs no simulation. Returns the flat table and writes it to
    `output/game.json`'s `accuracy` key (rows + breakdowns)."""
    setup = setup or environment_module.setup()
    arms = tuple(arms)
    unknown = [a for a in arms if a not in ACCURACY_ARMS]
    if unknown:
        raise ValueError(f"unknown accuracy arm {unknown}; arms: {ACCURACY_ARMS}")
    rows, detail = [], {}
    for path in paths:
        path = int(path)
        given = None
        if [a for a in arms if a != "E3"] and not curves_cached(path, seasons, arms, setup):
            given = path_input(path, seasons, setup)
        for season in seasons:
            t0 = time.perf_counter()
            e = get_trend(path, season, setup)
            actual = referee.true_curve(e, season[:2])       # once per (path, season), for every arm
            curves = get_curves(path, season, arms, setup, given=given)
            arm_records = {}
            for name in arms:
                d = metrics.accuracy(curves[name], e, actual=actual)
                arm_records[name] = d
                rows.append(_accuracy_row(path, season, name, d, curves[name]))
            # `decompose` is the truth's make-up, it does not depend on the arm (G6 tested): once
            dec_arm = "E1" if "E1" in arms else arms[0]
            detail[f"{path}_{season}"] = {
                "arms": arm_records, "decomposition": metrics.decompose(curves[dec_arm], e),
                "decomposition_arm": dec_arm,
                "referee_info": e.info, "phases": {int(d): list(v) for d, v in metrics.PHASES[season].items()},
                "window_weight": _window_weight(e, metrics.PHASES[season]),
                "input": (given.info().get(season) if given is not None else None),
                "curve_length": {name: _curve_length(curves[name]) for name in arms},
                "curve_info": {name: curve_info(curves[name]) for name in arms}}
            ia_game._progress(f"accuracy_p{path}_{season}", time.perf_counter() - t0, False,
                              setup.progress_path, arm_count=len(arms))
        del given
        gc.collect()
    table = pd.DataFrame(rows)
    record = ia_game.read_json(setup.game_path)
    if record.get("scale", setup.scale) != setup.scale:
        raise ValueError(f"{setup.game_path} is at scale {record['scale']}; this grid {setup.scale}")
    record["scale"] = setup.scale
    record["accuracy"] = md_game._plain({"scale": setup.scale, "arms": list(arms),
                                         "paths": [int(y) for y in paths], "seasons": list(seasons),
                                         "rows": rows, "detail": detail})
    ia_game.write_json(setup.game_path, record)
    return table


# ---------------------------------------------------------------------------
# The money grid
# ---------------------------------------------------------------------------


def ensure_calibration(setup: md_game.Setup) -> dict:
    """The α of the `rule` control arm: if there is no `output/calibration.json` Markdown calendar's
    calibration is run into **this case's** `output` (R11: no file to take over; 18 FULL runs, ~45 min)."""
    try:
        return md_game.read_calibration(setup)
    except FileNotFoundError:
        LOG.warning("no calibration.json: Markdown calendar's calibration is run into this case's output "
                    "(18 runs, %s)", setup.scale)
        md_game.calibrate(setup)
        return md_game.read_calibration(setup)


def totals_record(runs: dict, setup: md_game.Setup, paths, seasons, arms) -> dict:
    """`totals[path][arm]`: Markdown calendar's `summarise` over the union of the two test seasons' option
    tables (the sum of the two runs). A (path, arm) with a missing record or table does not enter."""
    out: dict = {}
    labels = [(md_game.LUMODA, None), (constants.CONTROL, None)] + [(constants.CONSUMER, k) for k in arms]
    for path in paths:
        path = int(path)
        for arm, curve_name in labels:
            label = curve_name or arm
            if arm == md_game.LUMODA:
                r = runs.get(run_name(path, md_game.LUMODA))
                if not r or not md_game._tables_exist(setup, r):
                    continue
                files = [r["option_table"].get(s) for s in seasons]
                records, side = [r], None
            else:
                records = [runs.get(run_name(path, arm, s, curve_name)) for s in seasons]
                if not all(records) or not all(md_game._tables_exist(setup, r) for r in records):
                    continue
                files = [r["option_table"] for r in records]
                side = {a: sum(float(r["side_effects"][a]) for r in records) for a in records[0]["side_effects"]}
            if None in files or len({r["measure_code"] for r in records}) != 1:
                continue
            t = pd.concat([pd.read_parquet(Path(setup.output) / d) for d in files], ignore_index=True)
            out.setdefault(str(path), {})[label] = {
                "metrics": md_metrics.summarise(t), **({"side_effects": side} if side is not None else {}),
                "valid": all(bool(r["valid"]) for r in records),
                "runs": [r["name"] for r in records]}
    return md_game._plain(out)


def _contribution_table(src: dict, arms, paths, field: str, inner: str) -> dict | None:
    """`{arm: {path: value}}`; None if an arm-path is missing (no cost can be computed)."""
    out: dict = {}
    for arm in arms:
        out[arm] = {}
        for path in paths:
            r = src.get(str(int(path)), {}).get(arm)
            if r is None or field not in r:
                return None
            out[arm][int(path)] = float(r[field][inner])
    return out


def cost_record(runs: dict, totals: dict, paths, seasons, arms) -> dict:
    """The money cost (`metrics.cost`): per season and for the two seasons' total. If an arm-path is
    missing that record stays `None` (a half grid must not silently print a wrong headline)."""
    if tuple(arms) != constants.MONEY_ARMS:
        return {"note": f"the cost needs every money arm: {constants.MONEY_ARMS}, run {tuple(arms)}"}
    out: dict = {}
    for season in seasons:
        contribution, side = {}, {}
        complete = True
        for arm in arms:
            contribution[arm], side[arm] = {}, {}
            for path in paths:
                r = runs.get(run_name(int(path), constants.CONSUMER, season, arm))
                if not r or "metrics" not in r:
                    complete = False
                    break
                contribution[arm][int(path)] = float(r["metrics"]["contribution"])
                side[arm][int(path)] = float(r["side_effects"]["revenue_gap_non_test"])
            if not complete:
                break
        out[season] = metrics.cost(contribution, side) if complete else None
    k = _contribution_table(totals, arms, paths, "metrics", "contribution")
    y = _contribution_table(totals, arms, paths, "side_effects", "revenue_gap_non_test")
    out["total"] = metrics.cost(k, y) if k is not None and y is not None else None
    return md_game._plain(out)


def _curve_overlap(identities: dict) -> list:
    """Arm pairs carrying **the same curve** within the same (path, season): if two arms use exactly the same
    curve the gap between them is 0 by definition. Not an error (the correction may have corrected
    nothing) but it must not stay silent.

    The overlap cannot be read from the run **key**: `engine.key_content` puts the run's **name** into the
    key too, so `E1_opt_AW24` and `E2a_opt_AW24` have different keys even if the curves are exactly the
    same (measured behaviour; `test_injected_curve_changes_the_key`). Different keys do **not** show that
    the injection works; the measure is the curve's content identity (`Learnt.identity()`)."""
    overlap = []
    for (path, season), arm_identity in sorted(identities.items()):
        inverse: dict = {}
        for arm, a in arm_identity.items():
            inverse.setdefault(a, []).append(arm)
        for arms in inverse.values():
            if len(arms) > 1:
                overlap.append({"path": int(path), "season": season, "arms": sorted(arms)})
    return overlap


def _summarise(record: dict, runs: dict, curve_identities: dict, setup: md_game.Setup,
               paths, seasons, arms) -> None:
    """Writes `totals`, `cost` and `curve_overlap` into `record`; the error of each is **swallowed** and
    recorded in `summary_error`.

    Why swallowed: these are reporting summaries, not the run itself. If one breaks (e.g. a missing key
    name) a 55-run, 5-hour grid must not stop — all the more as the body of `cost_record` first runs after
    a season's **five paths** are done, i.e. near the end of the grid: an error there would bring the grid
    down after every simulation had finished. The run records are on disk before this call; the summary is
    rebuilt in the next run or with `--cache-only --force`."""
    errors = {}
    for name, fn in (("totals", lambda: totals_record(runs, setup, paths, seasons, arms)),
                     ("cost", lambda: cost_record(runs, record.get("totals") or {}, paths,
                                                  seasons, arms)),
                     ("curve_overlap", lambda: _curve_overlap(curve_identities))):
        try:
            record[name] = fn()
        except Exception as e:                            # noqa: BLE001 — reporting does not stop the grid
            errors[name] = f"{type(e).__name__}: {e}"
            LOG.exception("the %s summary could not be built; the grid goes on, the run records are on disk", name)
    if errors:
        record["summary_error"] = errors
    else:
        record.pop("summary_error", None)


def money_grid(paths=constants.PATHS, seasons=constants.TEST_SEASONS,
               arms=constants.MONEY_ARMS, setup: md_game.Setup | None = None,
               control: bool = True, cache_only: bool = False, force: bool = False) -> dict:
    """Runs and measures the money grid in order (module note); `output/game.json` after every run. A grid
    stopped half way resumes from the cache (the `from_cache` field of `progress.jsonl` says so).

    `cache_only`: a run not in the cache is skipped, not run; `force`: measured again even if the record
    matches.

    The record's `curve_overlap` covers only **this pass's** arms: a pass narrowed with `--arm` erases the
    finding of an earlier full pass. The report must read it from a full pass.
    """
    setup = setup or environment_module.setup()
    todo = grid_list(paths, seasons, arms, control)
    record = ia_game.read_json(setup.game_path)
    if record.get("scale", setup.scale) != setup.scale:
        raise ValueError(f"{setup.game_path} is at scale {record['scale']}; this grid {setup.scale}")
    record["scale"] = setup.scale
    runs = record.setdefault("runs", {})
    path_records = record.setdefault("paths", {})
    cal = ensure_calibration(setup) if any(k.spec.arm == constants.CONTROL for k in todo) else None
    oracle: dict = {}
    curve_identities: dict = {}
    P, given, curves = None, None, {}
    for mr in todo:
        spec = mr.spec
        if P is None or P.path != spec.path:
            P, given, curves = None, None, {}
            gc.collect()                                   # the previous path's tables are released
            # It starts with no curve: the Lumoda and `rule` runs never call `learnt`
            P = CurvePath(spec.path, setup, "", {}, oracle)
            if any(k.curve is not None for k in todo if k.spec.path == spec.path):
                # The published connection once per path: records, exposure and the base learning together.
                # It is built even if the curves are cached: the `opt` arm also needs every field of
                # `Learnt` other than `life_cycle` (ε̂, weekday, size share, salvage, returns) and those come
                # from the learning. The cache saves the simulation (hours), not the input (minutes).
                given = path_input(spec.path, seasons, setup, P=P)
                P.give_learning(given.season_learnt)
        if mr.curve is not None:
            if spec.season not in curves:
                curves[spec.season] = get_curves(spec.path, spec.season, arms, setup, given=given)
            P.choose_arm(mr.curve, {spec.season: curves[spec.season][mr.curve]})
            identity = P.curve_identity(spec.season)
            curve_identities.setdefault((spec.path, spec.season), {})[mr.curve] = identity
        else:
            identity = None
            P.choose_arm("", {})
        if cache_only and not P.in_cache(spec, cal):
            ia_game._progress(spec.name, 0.0, False, setup.progress_path, skipped="not in the cache")
            continue
        r = md_game.run_one(spec, P, cal, runs.get(spec.name), force=force)
        if mr.curve is not None:
            r = {**r, "curve": mr.curve, "curve_identity": identity}
        runs[spec.name] = r
        path_records[str(spec.path)] = {**path_records.get(str(spec.path), {}), **P.info(),
                                        **({"curve_input": given.info()} if given is not None else {})}
        # The finished run to disk FIRST: if a summariser breaks this run's record is not lost
        ia_game.write_json(setup.game_path, record)
        _summarise(record, runs, curve_identities, setup, paths, seasons, arms)
        ia_game.write_json(setup.game_path, record)
    for c in _curve_overlap(curve_identities):
        LOG.warning("path %s %s: the arms %s carry the same curve (the same content identity); the gap "
                    "between them is 0 by definition", c["path"], c["season"], ", ".join(c["arms"]))
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _setup(scale: str) -> md_game.Setup:
    scale = scale.lower()
    root = environment_module.OUTPUT if scale == "full" else environment_module.OUTPUT / "small"
    return md_game.Setup(scale=scale, cache=root / "runs", output=root, learning=root / "learning")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m life_cycle_curve.game")
    sub = ap.add_subparsers(dest="command", required=True)
    ac = sub.add_parser("accuracy", help="the accuracy grid (no simulation; output/game.json)")
    mo = sub.add_parser("money", help="the money grid (FULL 55 runs, ~4–5 h; output/game.json)")
    al = sub.add_parser("all", help="accuracy, then money")
    for p in (ac, mo, al):
        p.add_argument("--path", type=int, action="append", help="only this path (repeatable)")
        p.add_argument("--season", action="append", choices=list(constants.TEST_SEASONS))
        p.add_argument("--arm", action="append", help="only this arm (repeatable)")
        p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    for p in (mo, al):
        p.add_argument("--no-control", action="store_true",
                       help="do not run the `rule` control arm (spec §7: narrowing the grid)")
        p.add_argument("--cache-only", action="store_true", help="do not run what is not in the cache")
        p.add_argument("--force", action="store_true", help="measure again even if the record matches")
    a = ap.parse_args(argv)
    setup = _setup(a.scale)
    paths = constants.PATHS if a.path is None else tuple(a.path)
    seasons = constants.TEST_SEASONS if a.season is None else tuple(a.season)
    ia_game.keep_awake()
    t0 = time.perf_counter()
    if a.command in ("accuracy", "all"):
        arms = ACCURACY_ARMS if a.arm is None else tuple(a.arm)
        unknown = [k for k in arms if k not in ACCURACY_ARMS]
        if unknown:
            ap.error(f"unknown accuracy arm {unknown}; arms: {ACCURACY_ARMS}")
        t = accuracy_grid(paths=paths, seasons=seasons, arms=arms, setup=setup)
        show = [s for s in ("path", "season", "arm", "wape", "symmetric_wape", "bias_phase1",
                            "bias_phase2", "tail_median", "tail_mean_abs", "coverage",
                            "last_week_min") if s in t.columns]
        with pd.option_context("display.width", 220, "display.max_rows", 600):
            print(t[show].round(4).to_string(index=False) if len(t) else "(empty grid)", flush=True)
        print(f"(the full table and the breakdowns: {setup.game_path} -> accuracy)", flush=True)
    if a.command in ("money", "all"):
        arms = constants.MONEY_ARMS if a.arm is None else tuple(a.arm)
        unknown = [k for k in arms if k not in constants.MONEY_ARMS]
        if unknown:
            ap.error(f"unknown money arm {unknown} (E0 is not a money arm); arms: {constants.MONEY_ARMS}")
        if not a.no_control:
            ensure_calibration(setup)            # before the grid: 18 runs, ~45 min (R11)
        k = money_grid(paths=paths, seasons=seasons, arms=arms, setup=setup,
                       control=not a.no_control, cache_only=a.cache_only, force=a.force)
        b = (k.get("cost") or {}).get("total")
        if b:
            print(f"cost (the two seasons' total): e3−e1 median {b['e3_minus_e1']['median']:,.0f}, "
                  f"e2a−e1 {b['e2a_minus_e1']['median']:,.0f}, e2b−e1 {b['e2b_minus_e1']['median']:,.0f}",
                  flush=True)
    print(f"{a.command} done: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
