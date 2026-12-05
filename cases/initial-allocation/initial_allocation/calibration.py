"""Calibration (spec §0/12, §4.1): chooses the arms' settings on SS24, without leakage; it
never looks at the game season (SS25). Task 8's grid reads the choices from
`output/calibration.json`.

    c = without_runs(tables, w)          # without runs: min_count, LightGBM parameters, uncertainty measure
    s = simulation(run_fn, c)            # 7 FULL runs: coverage cap on/off, curve steepness γ
    write(c, s, OUTPUT / "calibration.json"); d = read(...)

**The run is injected.** This module is a decision module: it does not import the engine
and does not read the hidden truth (`tests/test_leak.py`; the pattern of the warehouse to
store case's Ruling R5). The run and the measurement are done by `run_fn(name, spec) ->
dict` (`spec`: `CalibrationArm`); the returned dict has at least `availability` and
`season_end_leftover_pct`. The real runner is `game.calibration_runner`
(`python -m initial_allocation.game calibration`); it builds the arm with `build_arm`.

**Without runs** (`without_runs`). Decision day = the earliest initial allocation shipment
of SS24 Collection (`decision_day`; the published `shipment`, 2024-02-09): the only
Collection season closed on that day is SS23 (`learning.closed_seasons`). The learning
table is `learning.learning_table(tables, w, decision)` (SS23 only); the true share comes
from SS24's published data with `early_truth` (the censoring-adjusted demand of the first
6 weeks, `learning.early_demand`; the matrices up to the day after the early cutoff). The
measure is `share_wape` (below), the options weighted by their initial buy:

    lookalike    `lookalike.learn(table, min_count, season_kind="SS")`, min_count ∈ `MIN_COUNT_GRID`
    forecast     `Forecaster.train` num_leaves ∈ `NUM_LEAVES` × min_child_samples ∈
                 `MIN_CHILD_SAMPLES` (learning_rate, n_estimators from `DEFAULTS`)
    source       the one of the chosen lookalike and the chosen forecast with the smaller WAPE
    uncertainty  each of `UNCERTAINTY_MEASURES` per option; the one with the highest
                 Spearman rank correlation with the source's option WAPE

In every grid a tie goes to the first candidate (grid order). Lumoda's realised share and
the equal share enter the table only for context (`stage = "base"`). The forecast and the
measures are computed on an approximation of the candidate set the arm will see at
decision time, from public fields (`candidate_approx`); the WAPE on the stores where the
truth is observed.

**Share WAPE** (`share_wape`, `option_wape`). Per option, on the stores where the truth is
observed (the demand is defined): share and demand normalise to 1 on this set, WAPE =
Σ|share − true share| ÷ 2 (0 = the same shares, 1 = disjoint). A store without a share
gets 0; if the set has no share at all the share is equal; an option with a total demand
of 0 is left out. `share_wape` is the weighted mean over the options (equal without
weights).

**Uncertainty measures** (`UNCERTAINTY_MEASURES`; larger = more uncertain):

    lookalike_spread               `lookalike.uncertainty`: the coefficient of variation of
                                   the lookalike options' relative store rates (weighted by
                                   the absolute forecast)
    lookalike_level                the hierarchy level the index chose (the overall level =
                                   little lookalike)
    lookalike_forecast_divergence  the total variation distance between the lookalike and
                                   the forecast shares (the two models' disagreement)

**Hold curve** (`hold_curve`): `t_o = clip(t̄ · (u_o / ū)^γ, 0, 2t̄)`, then scaled
multiplicatively so that the weighted mean is t̄ and clipped again (until it converges). ū
is the weighted mean, the weight the option's initial buy (the shippable upper bound U is
proportional to 70% of the initial buy; U depends on the DC at decision time, so it is not
known in advance); an option without a measure takes ū (t = t̄).

**Simulation** (`simulation`; the SS24 window, path 0, `Settings.season =
CALIBRATION_SEASON`; the arms are Lumoda on SS25). First `lumoda` (the reference; the
published world, cached, not part of the choice), then:

    1. lookalike and forecast, capped and uncapped, t = 0 (4 runs)
    2. the best of them (`choice`): cap = its cap, the uncertainty's base = its arm
    3. uncertainty (t̄ = `UNCERTAINTY_TBAR`), γ ∈ `GAMMA_GRID` (3 runs); the best one's γ

`choice`: among those less than `THRESHOLD_PTS` (0.3) points behind the highest
season-long availability, the one with the lowest season-end leftover (a tie goes to the
first). The metrics are defined in the `metrics` module (`availability`,
`season_end_leftover_pct`; the same definition as the game's metrics).
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from initial_allocation import constants, forecast, learning, lookalike, source
from initial_allocation.apportion import candidate_mask
from initial_allocation.policy import ForecastArm, LookalikeArm, Settings, UncertaintyArm

FILE = constants.OUTPUT / "calibration.json"

# Ruling R24: the first grid's choices ({3, 5, 10}, {15, 31} × {20, 50}) sat on the edge; it
# was widened ({3..40}, {15, 31, 63} × {20..200}); min_count 40 and num_leaves 63 again came
# out on the edge, it was extended once more in that direction (80, 127) and stopped there
MIN_COUNT_GRID = (3, 5, 10, 20, 40, 80)
NUM_LEAVES = (15, 31, 63, 127)
MIN_CHILD_SAMPLES = (20, 50, 100, 200)
GAMMA_GRID = (0.5, 1.0, 2.0)
UNCERTAINTY_MEASURES = ("lookalike_spread", "lookalike_level", "lookalike_forecast_divergence")
THRESHOLD_PTS = 0.3        # the availability tie in the choice (points)
REQUIRED_METRICS = ("availability", "season_end_leftover_pct")
_CONVERGENCE = 1e-12
_MAX_ROUNDS = 200


# ---------------------------------------------------------------------------
# Share WAPE and rank correlation
# ---------------------------------------------------------------------------


def option_wape(share: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """option -> WAPE (module note). `share`: `option, store, share`; `truth`: `option,
    store, demand` (NaN = not observed). An option without rows / with a total demand of 0
    is not in the result."""
    g = truth.loc[truth["demand"].notna().to_numpy(), ["option", "store", "demand"]]
    df = g.merge(share[["option", "store", "share"]], on=["option", "store"], how="left", validate="1:1")
    df["share"] = df["share"].fillna(0.0).astype(float)
    group = df.groupby("option")
    df = df.assign(td=group["demand"].transform("sum"), ts=group["share"].transform("sum"),
                   n=group["demand"].transform("size"))
    df = df[(df["td"] > 0).to_numpy()]
    p = np.where(df["ts"] > 0, df["share"] / df["ts"].where(df["ts"] > 0, 1.0), 1.0 / df["n"])
    gap = pd.Series(np.abs(p - df["demand"] / df["td"]), index=df.index)
    return (gap.groupby(df["option"]).sum() / 2.0).rename("wape")


def share_wape(share: pd.DataFrame, truth: pd.DataFrame, weight: Mapping | pd.Series | None = None) -> float:
    """The weighted mean of the option WAPEs (`weight`: option -> weight; equal without)."""
    w = option_wape(share, truth)
    if w.empty:
        return float("nan")
    a = np.ones(len(w)) if weight is None else pd.Series(weight).reindex(w.index).to_numpy(dtype=float)
    if not np.isfinite(a).all() or a.sum() <= 0:
        raise ValueError("share_wape: the weight must be finite in every option, with a positive total")
    return float((w.to_numpy() * a).sum() / a.sum())


def spearman(x, y) -> float:
    """Spearman rank correlation (tied values get the mean rank); on the pairs where both are
    finite. NaN with fewer than two pairs or a constant series."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    known = np.isfinite(x) & np.isfinite(y)
    if known.sum() < 2:
        return float("nan")
    rx = pd.Series(x[known]).rank().to_numpy()
    ry = pd.Series(y[known]).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------------
# Hold curve and choice
# ---------------------------------------------------------------------------


def hold_curve(u: pd.Series, weight: pd.Series, gamma: float,
               tbar: float = constants.UNCERTAINTY_TBAR) -> pd.Series:
    """option -> t_o (module note; with the index of `u`). `weight` covers every option of
    `u`."""
    a = pd.Series(weight).reindex(u.index).to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a < 0).any() or a.sum() <= 0:
        raise ValueError("hold_curve: the weight must be finite and non-negative in every option, "
                         "with a positive total")
    if not 0.0 < tbar < 0.5:
        raise ValueError(f"tbar must be in (0, 0.5) (2t̄ < 1): {tbar}")
    value = u.to_numpy(dtype=float)
    known = np.isfinite(value)
    if (value[known] < 0).any():
        raise ValueError("hold_curve: the uncertainty cannot be negative")
    mean = float((value[known] * a[known]).sum() / a[known].sum()) if known.any() and a[known].sum() > 0 else 0.0
    if float(gamma) == 0.0 or mean <= 0:
        return pd.Series(tbar, index=u.index, dtype=float)
    ratio = np.where(known, value / mean, 1.0)
    t = np.clip(tbar * ratio ** float(gamma), 0.0, 2 * tbar)
    for _ in range(_MAX_ROUNDS):
        m = float((t * a).sum() / a.sum())
        if abs(m - tbar) < _CONVERGENCE:
            break
        if m <= 0:
            raise ValueError("hold_curve: every t is zero, the mean cannot be scaled to t̄")
        t = np.clip(t * tbar / m, 0.0, 2 * tbar)
    else:
        raise RuntimeError("hold_curve: the mean did not converge to t̄ (the 2t̄ bound binds)")
    return pd.Series(t, index=u.index, dtype=float)


def choice(rows: list[dict], threshold: float = THRESHOLD_PTS) -> dict:
    """Among those less than `threshold` points behind the best availability, the one with
    the lowest season-end leftover (a tie goes to the first row)."""
    if not rows:
        raise ValueError("choice: no rows")
    best = max(float(s["availability"]) for s in rows)
    near = [s for s in rows if best - float(s["availability"]) < threshold]
    return min(near, key=lambda s: float(s["season_end_leftover_pct"]))


# ---------------------------------------------------------------------------
# Without runs: learn on SS23, measure on SS24
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Offline:
    """The choices without runs (module note). `table`: one row per candidate (`stage`,
    `candidate`, `wape` or `spearman`, `chosen`, ...). `index`, `forecaster`: the objects
    learnt with the chosen settings (SS23). `uncertainty`, `weight`: SS24 Collection
    option_id -> the chosen measure's value / the initial buy."""

    min_count: int
    forecast_parameters: dict
    uncertainty_measure: str
    table: pd.DataFrame = field(repr=False)
    source: str = "lookalike"
    decision_day: pd.Timestamp | None = None
    index: object = field(default=None, repr=False)
    forecaster: object = field(default=None, repr=False)
    uncertainty: pd.Series = field(default=None, repr=False)
    weight: pd.Series = field(default=None, repr=False)


def decision_day(tables: Mapping[str, pd.DataFrame], w, season: str = constants.CALIBRATION_SEASON) -> pd.Timestamp:
    """The earliest initial allocation shipment of the season's `LINE` options (the
    published `shipment`): the engine's decision day is the shipment day of the farthest
    candidate store, so the earliest one is this season's first decision."""
    opt = source.game_options(w, season)
    skus = set(w.products["product_id"].astype(str).to_numpy()[np.isin(np.asarray(w.sku_option), opt)])
    s = tables["shipment"]
    selected = ((s["type"] == "initial_allocation").fillna(False).to_numpy(dtype=bool)
                & s["product_id"].astype(str).isin(skus).to_numpy())
    if not selected.any():
        raise ValueError(f"{season}: no {constants.LINE} initial allocation")
    return pd.Timestamp(s.loc[selected, "date"].min()).normalize()


def early_truth(tables: Mapping[str, pd.DataFrame], w, season: str = constants.CALIBRATION_SEASON) -> pd.DataFrame:
    """The early demand of the season's `LINE` options from the published data
    (`learning.EARLY_COLUMNS`): the matrices up to the day after the early cutoff (the window
    cutoff included), the arrivals the whole initial allocation."""
    opt = source.game_options(w, season)
    narrow = learning.narrow(tables, w, opt)
    end = source.early_cutoff(w, season) + pd.Timedelta(days=1)
    sales, in_stock = source.daily_matrices(narrow, w, end)
    try:
        return learning.early_demand(sales, in_stock, source.build_map(w), w, opt, learning.first_arrivals(narrow, w))
    finally:
        del sales, in_stock


def candidate_approx(w, cmap, o: int) -> np.ndarray:
    """[M] the pre-decision approximation of the arm's candidate set:
    `apportion.candidate_mask` without knowing the closure decisions and today's opening
    (a store opened by the launch, not closed before the launch)."""
    M = len(w.stores)
    view = SimpleNamespace(world=w, closing_decided=np.zeros(M, dtype=bool), store_open=np.zeros(M, dtype=bool))
    return candidate_mask(view, int(o), cmap)


def _long(options, matrix: np.ndarray, candidate: np.ndarray) -> pd.DataFrame:
    """The `option, store, share` table of the candidate cells of an [n, M] share matrix."""
    i, m = np.nonzero(candidate)
    return pd.DataFrame({"option": np.asarray(options, dtype=np.int64)[i], "store": m.astype(np.int64),
                         "share": matrix[i, m].astype(float)})


def _lookalike_compute(index, attrs: pd.DataFrame, candidate: np.ndarray):
    """(share [n, M], level [n], spread [n])."""
    n, M = candidate.shape
    share, level, spread = np.zeros((n, M)), np.zeros(n), np.zeros(n)
    for i in range(n):
        row = attrs.iloc[i]
        e, d, _ = index.index(row, candidate[i])
        share[i] = np.where(candidate[i], e, 0.0)
        level[i] = d
        spread[i] = lookalike.uncertainty(index, row, candidate[i])
    return share, level, spread


def _forecast_share(fc, w, attrs: pd.DataFrame, candidate: np.ndarray) -> np.ndarray:
    i, m = np.nonzero(candidate)
    rows = attrs.iloc[i].reset_index(drop=True)
    rows["store"] = m
    X = forecast.features(rows, w.stores, fc.history_mix)
    share = np.zeros(candidate.shape)
    share[i, m] = fc.predict(X)
    return share


def _normal(share: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    p = np.where(candidate, share, 0.0)
    t = p.sum(axis=1, keepdims=True)
    equal = candidate / np.maximum(candidate.sum(axis=1, keepdims=True), 1)
    return np.where(t > 0, p / np.where(t > 0, t, 1.0), equal)


def _candidates(w, cmap, opt: np.ndarray) -> np.ndarray:
    """[n, M] the options' candidate approximation (`candidate_approx`), in the order of `opt`."""
    if not len(opt):
        return np.zeros((0, len(w.stores)), bool)
    return np.stack([candidate_approx(w, cmap, o) for o in opt])


def _measures(lookalike_share: np.ndarray, level: np.ndarray, spread: np.ndarray, forecast_share: np.ndarray,
              candidate: np.ndarray) -> dict[str, np.ndarray]:
    """The per-option values of `UNCERTAINTY_MEASURES` (module note)."""
    divergence = 0.5 * np.abs(_normal(lookalike_share, candidate) - _normal(forecast_share, candidate)).sum(axis=1)
    return {"lookalike_spread": spread, "lookalike_level": level, "lookalike_forecast_divergence": divergence}


def uncertainty_measures(index, forecaster, w, cmap, options) -> dict[str, np.ndarray]:
    """The uncertainty measures of `options` (indexes, in this order), with the learnt
    `index` and `forecaster`, on the arm's pre-decision candidate approximation (the
    computation of `without_runs`; for the game season's `t_o` in Task 8)."""
    opt = np.asarray(options, dtype=np.int64)
    attrs = learning.option_attributes(w, opt)
    candidate = _candidates(w, cmap, opt)
    lookalike_share, level, spread = _lookalike_compute(index, attrs, candidate)
    return _measures(lookalike_share, level, spread, _forecast_share(forecaster, w, attrs, candidate), candidate)


def _lumoda_share(tables, w, options) -> pd.DataFrame:
    """Lumoda's realised initial allocation units from the published `shipment` (context)."""
    s = tables["shipment"]
    s = s[(s["type"] == "initial_allocation").fillna(False).to_numpy(dtype=bool)]
    sku = pd.Index(w.products["product_id"].astype(str)).get_indexer(s["product_id"].astype(str))
    m = pd.Index(w.stores["store_id"].astype(str)).get_indexer(s["destination"].astype(str))
    known = (sku >= 0) & (m >= 0)
    df = pd.DataFrame({"option": np.asarray(w.sku_option)[sku[known]], "store": m[known],
                       "share": s["units"].to_numpy()[known].astype(float)})
    df = df[np.isin(df["option"], options)]
    # grouped by the option and store indexes (row order of the world): the same in both editions
    return df.groupby(["option", "store"], as_index=False)["share"].sum()


def without_runs(tables: Mapping[str, pd.DataFrame], w, *, season: str = constants.CALIBRATION_SEASON,
                 decision: pd.Timestamp | None = None, truth: pd.DataFrame | None = None) -> Offline:
    """The choice without runs of the module note. `tables` the published tables
    (`source.DAILY_TABLES`; learning reads what precedes the decision day); without `truth`,
    `early_truth(tables, w, season)`. Without `decision`, `decision_day(tables, w, season)`."""
    decision = decision_day(tables, w, season) if decision is None else pd.Timestamp(decision).normalize()
    if truth is None:
        truth = early_truth(tables, w, season)
    learnt = learning.learning_table(tables, w, decision)
    cmap = source.build_map(w)
    opt = source.game_options(w, season)
    attrs = learning.option_attributes(w, opt)
    candidate = _candidates(w, cmap, opt)
    initial_buy = pd.Series(np.asarray(w.initial_buy, dtype=float)[opt], index=opt)
    rows: list[dict] = []

    def wape_row(stage: str, name: str, share: np.ndarray, **extra) -> dict:
        p = _long(opt, share, candidate)
        s = {"stage": stage, "candidate": name, "wape": share_wape(p, truth, initial_buy),
             "n_option": int(len(option_wape(p, truth))), **extra}
        rows.append(s)
        return s

    # context: Lumoda's realised share and the equal share
    lum = _lumoda_share(tables, w, opt)
    s = {"stage": "base", "candidate": "lumoda", "wape": share_wape(lum, truth, initial_buy),
         "n_option": int(len(option_wape(lum, truth)))}
    rows.append(s)
    wape_row("base", "equal", candidate.astype(float))

    # lookalike: the min_count grid
    lookalike_result = {}
    for min_count in MIN_COUNT_GRID:
        e = lookalike.learn(learnt, min_count, season_kind="SS").freeze()
        computed = _lookalike_compute(e, attrs, candidate)
        lookalike_result[min_count] = (e, computed, wape_row("lookalike", f"min_count={min_count}", computed[0],
                                                             min_count=min_count))
    min_count = min(MIN_COUNT_GRID, key=lambda k: (lookalike_result[k][2]["wape"], MIN_COUNT_GRID.index(k)))

    # forecast: num_leaves × min_child_samples
    forecast_result = []
    for nl in NUM_LEAVES:
        for mcs in MIN_CHILD_SAMPLES:
            p = {**forecast.DEFAULTS, "num_leaves": nl, "min_child_samples": mcs}
            fc = forecast.Forecaster.train(learnt, w.stores, p).freeze()
            share = _forecast_share(fc, w, attrs, candidate)
            d = fc.validation
            forecast_result.append((p, fc, share, wape_row(
                "forecast", f"num_leaves={nl},min_child_samples={mcs}", share, num_leaves=nl, min_child_samples=mcs,
                deviance_share_model=d.get("deviance_share_model", np.nan),
                deviance_model=d.get("deviance_model", np.nan))))
    k = min(range(len(forecast_result)), key=lambda i: (forecast_result[i][3]["wape"], i))
    parameters, fc, forecast_share_m, forecast_row = forecast_result[k]

    index, (lookalike_share_m, level, spread), lookalike_row = lookalike_result[min_count]
    lookalike_row["chosen"] = forecast_row["chosen"] = True
    source_name = "lookalike" if lookalike_row["wape"] <= forecast_row["wape"] else "forecast"
    source_share = lookalike_share_m if source_name == "lookalike" else forecast_share_m

    # uncertainty measures: Spearman with the source's option WAPE
    measures = _measures(lookalike_share_m, level, spread, forecast_share_m, candidate)
    ow = option_wape(_long(opt, source_share, candidate), truth).reindex(opt).to_numpy()
    rho = {}
    for name in UNCERTAINTY_MEASURES:
        rho[name] = spearman(measures[name], ow)
        rows.append({"stage": "uncertainty", "candidate": name, "spearman": rho[name],
                     "n_option": int((np.isfinite(measures[name]) & np.isfinite(ow)).sum()),
                     "source": source_name})
    measure = max(UNCERTAINTY_MEASURES, key=lambda a: (rho[a] if np.isfinite(rho[a]) else -np.inf,
                                                       -UNCERTAINTY_MEASURES.index(a)))
    for s in rows:
        if s["stage"] == "uncertainty" and s["candidate"] == measure:
            s["chosen"] = True

    table = pd.DataFrame([{**s, "chosen": bool(s.get("chosen", False))} for s in rows])
    ids = w.options["option_id"].astype(str).to_numpy()[opt]
    return Offline(min_count=int(min_count), forecast_parameters=dict(parameters), uncertainty_measure=measure,
                   table=table, source=source_name, decision_day=decision, index=index, forecaster=fc,
                   uncertainty=pd.Series(np.asarray(measures[measure], dtype=float), index=ids, name=measure),
                   weight=pd.Series(initial_buy.to_numpy(), index=ids, name="initial_buy"))


# ---------------------------------------------------------------------------
# Simulation (SS24, 7 FULL runs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CalibrationArm:
    """The definition of a calibration run (goes to `run_fn`; `build_arm` builds the arm).

    arm       "lumoda" (the reference; Lumoda itself) | "lookalike" | "forecast" | "uncertainty"
    settings  the arm's `Settings` (`season = CALIBRATION_SEASON`); the base's settings under uncertainty
    base      the uncertainty's share source ("lookalike" | "forecast")
    gamma     the steepness of the uncertainty curve
    t_o       under uncertainty option_id -> hold rate"""

    arm: str
    settings: Settings
    base: str | None = None
    gamma: float | None = None
    t_o: Mapping[str, float] | None = field(default=None, repr=False)

    def parameters(self) -> dict:
        """The `parameters` that go into the run key (the learnt objects and t_o enter through
        the arm's own `parameters()`)."""
        p = {"block": "calibration", "arm": self.arm}
        if self.base is not None:
            p["base"] = self.base
        if self.gamma is not None:
            p["gamma"] = float(self.gamma)
        return p


@dataclass(frozen=True, eq=False)
class Simulation:
    """The simulation choices; `table` one row per run (`stage`, `name`, `arm`, `cap`,
    `gamma`, the metrics of `run_fn`, `chosen`)."""

    cap: bool
    gamma: float
    uncertainty_base: str
    table: pd.DataFrame = field(repr=False)


def build_arm(spec: CalibrationArm, offline: Offline, base, cmap):
    """The initial allocation arm of `spec` (a new object per run); None for `lumoda`
    (Lumoda itself)."""
    if spec.arm == "lumoda":
        return None
    if spec.arm == "lookalike":
        return LookalikeArm(base, cmap, spec.settings, index=offline.index)
    if spec.arm == "forecast":
        return ForecastArm(base, cmap, spec.settings, forecaster=offline.forecaster)
    if spec.arm == "uncertainty":
        if spec.base not in ("lookalike", "forecast") or spec.t_o is None:
            raise ValueError("uncertainty: needs a base (lookalike | forecast) and t_o")
        return UncertaintyArm(build_arm(CalibrationArm(spec.base, spec.settings), offline, base, cmap), spec.t_o)
    raise ValueError(f"unknown calibration arm: {spec.arm!r}")


def _gamma_name(g: float) -> str:
    return f"{float(g):g}"


def simulation(run_fn, offline: Offline) -> Simulation:
    """The simulation of the module note; `run_fn(name, spec) -> dict` once per run."""
    rows: list[dict] = []

    def measure(stage: str, name: str, spec: CalibrationArm) -> dict:
        metrics = dict(run_fn(name, spec))
        missing = [m for m in REQUIRED_METRICS if m not in metrics]
        if missing:
            raise KeyError(f"run_fn metric missing ({name}): {missing}")
        s = {"stage": stage, "name": name, "arm": spec.arm, "base": spec.base, "cap": bool(spec.settings.cap),
             "gamma": spec.gamma, **metrics, "chosen": False}
        rows.append(s)
        return s

    measure("reference", "lumoda", CalibrationArm("lumoda", Settings(season=constants.CALIBRATION_SEASON, cap=False)))

    cap_rows = []
    for arm in ("lookalike", "forecast"):
        for cap in (True, False):
            name = f"cal_{arm}_{'capped' if cap else 'uncapped'}"
            cap_rows.append(measure("cap", name, CalibrationArm(arm, Settings(season=constants.CALIBRATION_SEASON,
                                                                              hold=0.0, cap=cap))))
    best = choice(cap_rows)
    best["chosen"] = True
    base, cap = best["arm"], bool(best["cap"])

    gamma_rows = []
    for g in GAMMA_GRID:
        t_o = hold_curve(offline.uncertainty, offline.weight, g)
        spec = CalibrationArm("uncertainty", Settings(season=constants.CALIBRATION_SEASON, cap=cap), base=base,
                              gamma=float(g), t_o={str(o): float(v) for o, v in t_o.items()})
        s = measure("gamma", f"cal_uncertainty_g{_gamma_name(g)}", spec)
        s.update(t_mean=float((t_o * offline.weight.reindex(t_o.index)).sum() / offline.weight.sum()),
                 t_min=float(t_o.min()), t_max=float(t_o.max()))
        gamma_rows.append(s)
    best_g = choice(gamma_rows)
    best_g["chosen"] = True
    return Simulation(cap=cap, gamma=float(best_g["gamma"]), uncertainty_base=base,
                      table=pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------


def _json_value(x):
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):     # a numpy scalar
        x = x.item()
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, pd.Timestamp):
        return x.date().isoformat()
    return x


def _records(df: pd.DataFrame) -> list[dict]:
    return [{c: _json_value(v) for c, v in r.items()} for r in df.to_dict("records")]


def at_grid_edges(c: Offline) -> list[str]:
    """The parameters chosen at the edge of the grid (Ruling R24: a choice at the edge shows
    the grid is in the wrong place; what stays on the edge in the last grid too is written
    here)."""
    edge = []
    for name, value, grid in (("min_count", c.min_count, MIN_COUNT_GRID),
                              ("num_leaves", c.forecast_parameters.get("num_leaves"), NUM_LEAVES),
                              ("min_child_samples", c.forecast_parameters.get("min_child_samples"),
                               MIN_CHILD_SAMPLES)):
        if value in (min(grid), max(grid)):
            edge.append(name)
    return edge


def _chosen_spearman(table: pd.DataFrame) -> float | None:
    if table.empty or "stage" not in table:
        return None
    r = table[(table["stage"] == "uncertainty").to_numpy() & table["chosen"].to_numpy(dtype=bool)]
    return float(r["spearman"].iloc[0]) if len(r) else None


def _gamma_range(table: pd.DataFrame, column: str) -> float | None:
    if table.empty or "stage" not in table:
        return None
    g = table.loc[(table["stage"] == "gamma").to_numpy(), column]
    return float(g.max() - g.min()) if len(g) else None


def as_dict(c: Offline, s: Simulation) -> dict:
    """The form that goes to JSON (Task 8 reads it). The strength of the uncertainty signal is
    written out: the chosen measure's Spearman and the availability / season-end leftover
    range of the γ runs (points; if the range is smaller than `THRESHOLD_PTS` the γ choice
    was made by the tie rule, from the season-end leftover)."""
    return {
        "season": constants.CALIBRATION_SEASON,
        "decision_day": None if c.decision_day is None else pd.Timestamp(c.decision_day).date().isoformat(),
        "min_count": int(c.min_count),
        "hierarchy": [list(d) for d in lookalike.HIERARCHY],
        "forecast_parameters": {k: _json_value(v) for k, v in c.forecast_parameters.items()},
        "source": c.source,
        "uncertainty_measure": c.uncertainty_measure,
        "cap": bool(s.cap),
        "gamma": float(s.gamma),
        "uncertainty_base": s.uncertainty_base,
        "tbar": constants.UNCERTAINTY_TBAR,
        "grid": {"min_count": list(MIN_COUNT_GRID), "num_leaves": list(NUM_LEAVES),
                 "min_child_samples": list(MIN_CHILD_SAMPLES), "gamma": list(GAMMA_GRID)},
        "at_grid_edge": at_grid_edges(c),
        "uncertainty_spearman": _chosen_spearman(c.table),
        "gamma_availability_range_pts": _gamma_range(s.table, "availability"),
        "gamma_leftover_range_pts": _gamma_range(s.table, "season_end_leftover_pct"),
        "gamma_threshold_pts": THRESHOLD_PTS,
        "offline": _records(c.table),
        "simulation": _records(s.table),
    }


def write(c: Offline, s: Simulation, path=FILE, **extra) -> Path:
    """Writes the choices (and the `extra` fields, e.g. the time) as JSON (first under a
    temporary name, then in place)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps({**as_dict(c, s), **{k: _json_value(v) for k, v in extra.items()}},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)
    return path


def read(path=FILE) -> dict:
    """The file of `write` (a dict)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
