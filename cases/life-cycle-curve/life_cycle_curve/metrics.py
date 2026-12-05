"""Metrics: how wrong is the curve, what is the truth made of, what does it cost (spec K4, K6, §8 R5/R6).

    accuracy(curve, e, ...)     dict   primary: λ0-weighted WAPE + phase ÷ window ratio + weekly/tail breakdown
    decompose(curve, e, ...)    dict   secondary: the TRUE trend's make-up (life / seasonal / store-day / ...), no residual
    cost(contribution, side)    dict   money: E3−E1 (headline), E2a−E1, E2b−E1; path median and direction count
    phase_weeks(...)            Phases the phase and window weeks from the published season dates (`PHASES`)

On the measurement side: it reads `referee` (the hidden truth's trend) on purpose; the decision modules
cannot import it (`tests/test_leak.py`). Plain pandas/numpy; it loads neither the world nor the engine, the
`Trend` comes ready.

**Ruling B4.** `curve` and `e` (a `referee.Trend`) are taken; the true curve is
`referee.true_curve(e, season_type)`, the weight `e.table["lam0"]` (character included; the true size of
demand). There is no separate weight parameter. `actual` only reuses a true curve already computed for
the same `e` (heavy).

**Unit and pooling.** The unit of measurement is the (subcategory × wave) group, the same as learning. The
hidden truth's τ is drawn once per subcategory, there is no wave dimension (F3): the waves are pooled
weighted by λ0, the `sub` breakdown has no waves. The forecast curve is read with the consumer's reading
rule (`markdown_calendar.learning`: the subcategory curve, else the category, else the line, else a flat 1;
beyond the last week the last value).

**WAPE (weekly ratio).** The curve `multiplier(h)` is relative to week 0 from the launch; its ratio to the
true curve `c(h) ÷ t(h)` multiplies the group's **demand** that week by that much. The group-week demand is
`w` (λ0), so `WAPE = Σ w·|c ÷ t − 1| ÷ Σ w` (= Σ|forecast − actual| ÷ Σ actual). **It is asymmetric:**
over-forecasting is penalised without bound, under-forecasting at most by 1 (c = 0); against the arms that
over-forecast (E1, E2b) it slightly favours E0, which partly under-forecasts (phase 1 bias 0.558). So
`symmetric_wape = Σ w·|log(c ÷ t)| ÷ Σ w` is given beside it (k times too much and k times too little
equal); every comparison of E0 with the other arms must read both. A week is measured where the true
curve is defined and `w > 0`; beyond where the true curve ends nothing is measured (`coverage`).

**Phase ÷ window** (diagnosis note §4): the curve's weekly mean in the phase and in the window, phase ÷
window (half-open `[start, end)` weeks; `Phases`). Subcategories/waves are pooled **by the window λ0** (the
group's phase demand = the window demand × the ratio): the pooled ratio `Σ w_window · ratio ÷ Σ w_window`.
`trend_bias` = forecast ÷ actual.

**Weekly breakdown and tail (R6).** The λ0 weight lightens the late weeks; so `weekly` gives for every week
the **unweighted** numbers too (`n` groups, `median` = the median of c÷t, `mean_abs` = the mean |c÷t − 1|;
beside them the weighted counterpart and the week's weight share) and `tail` makes `tail_week` and later
(over the group-week pairs, unweighted) a separate row. E2b rising above E1 in the late weeks shows in this
row, not in the combined measure.

**Decomposition (secondary).** In the `referee` table the partial products `s_k = days × Π_(j≤k)
component_j` (`s_0 = days`) are each a "curve" (`true_curve(column=s_k)`): component `k`'s
**conditional** curve is `curve_k ÷ curve_(k-1)`. The step ratio `R_k` = the phase ÷ window ratio of the
`s_k` curve, the component's ratio `r_k = R_k ÷ R_(k-1)`, `R_0 = 1`. Telescope: `Π r_k = R_6` = the true
ratio, **no residual**; the pooling is on `R_k` (a λ0-weighted mean), so it is exact for the pool too. The
order is `referee.TREND_COMPONENTS` (static, life, drift, seasonal, store-day, cannibalisation);
`calendar_day` is outside the trend. `static` is the cell scale and the cell-mix shift (close to 1 for a
fixed cell set per week). Every component is conditional on the ones before it: for separable components
the steps do not depend on the order, for cell-specific components they do.

**What this output says and what it does not.** The arms make a single curve; it has to carry life,
seasonality and calendar together (the case's premise) and the curve has no components. So there is **no
honest way to share** an arm's error among components: deriving the components from the arm's own curve
is impossible, deriving them from the truth's components gives every arm the same number and produces
"the error is in life" by definition. So `decompose` says **what the truth's trend is made of**:
`components` (r_k, their product is `actual`), `log_share` (`log r_k ÷ log actual`, summing to 1: how much
of the fall is the product's own curve, how much seasonality, store-day ...) and `non_life` (the product
of the components other than life and static: the multiplier a pure life curve would miss). `components`,
`log_share`, `non_life` **do not depend on the arm** (fixed by a test); only `forecast` and
`bias = forecast ÷ actual` depend on the arm. A sentence like "the error is in the life component" cannot be
drawn from this output.

**Cost.** The money grid runs `ARMS = (E1, E2a, E2b, E3)` (R5). The input is `{arm: {path: opt's season
contribution}}` (for one season). The headline is `e3_minus_e1` (the oracle curve's contribution gap to E1;
**negative** in this data, so it cannot be read as "the cost of misreading the curve"), the correction's
return `e2a_minus_e1` and `e2b_minus_e1`; each the median of the path gaps and how many paths share the
median's sign. The revenue flowing to options outside the test (SIDE EFFECT, K6/Markdown calendar R31)
comes back **in the same structure but under a separate key**, and enters no part of the headline.

**Order.** The (subcategory, category, wave) groups are visited in the canonical (Turkish) order of their
labels (`ordering`): the WAPE and the pooled ratios are float sums in that order, and the `sub` dicts are
written in it.
"""

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd
from markdown_calendar import constants as markdown_constants

from life_cycle_curve import constants as case_constants
from life_cycle_curve import ordering, referee

ARMS = case_constants.MONEY_ARMS          # the single source is `constants.MONEY_ARMS` (R5)
# Spec R6: the late-season region where E2b rises above E1 (week 20: 1.124)
TAIL_WEEK = 20
# The dates published per wave in the two measured test seasons (`season` table: launch, markdown, exit)
SEASON_DATES = {
    "AW24": {1: ("2024-08-19", "2025-01-02", "2025-02-24"), 2: ("2024-09-23", "2025-01-02", "2025-02-24"),
             3: ("2024-10-28", "2025-01-02", "2025-02-24")},
    "SS25": {1: ("2025-02-10", "2025-06-30", "2025-08-25"), 2: ("2025-03-17", "2025-06-30", "2025-08-25"),
             3: ("2025-04-21", "2025-06-30", "2025-08-25")},
}
DECISION_WEEKS_BEFORE = 3   # decision: 3 weeks before the markdown's Monday (AW24: 9 December 2024, diagnosis note)
WINDOW_WEEKS = 4            # window: the 28 days before the decision
COMPONENT_ORDER = referee.TREND_COMPONENTS
MATCH_RTOL = 1e-9           # the relative gap allowed between the components' product and `lam0_trend`
_LIFE = "life"


class Phases(NamedTuple):
    """Half-open `[start, end)` ranges in weeks from launch: the rate window before the decision, phase 1
    (full price), phase 2 (markdown)."""

    window: tuple[int, int]
    phase1: tuple[int, int]
    phase2: tuple[int, int]


def phase_weeks(launch, markdown, exit_, decision=None) -> Phases:
    """The phase and window weeks from the published dates (diagnosis note §4; for AW24 wave 1 `decision`
    is 9 December).

    `a = (decision − launch) ÷ 7` (whole weeks): window `[a−4, a)`, phase 1 `[a+1, ⌊markdown ÷ 7⌋)`, phase 2
    `[⌈markdown ÷ 7⌉, ⌈exit ÷ 7⌉)`; the partial week in which the markdown starts (both full price and
    markdown) enters no phase. Without `decision`, 3 weeks before the markdown's Monday."""
    launch, markdown, exit_ = (pd.Timestamp(x) for x in (launch, markdown, exit_))
    decision = pd.Timestamp(decision) if decision is not None else (
        markdown - pd.Timedelta(days=int(markdown.weekday()) + 7 * DECISION_WEEKS_BEFORE))
    a = (decision - launch).days // 7
    md, ex = (markdown - launch).days, (exit_ - launch).days
    return Phases(window=(a - WINDOW_WEEKS, a), phase1=(a + 1, md // 7), phase2=(-(-md // 7), -(-ex // 7)))


PHASES = {season: {wave: phase_weeks(*dates) for wave, dates in waves.items()}
          for season, waves in SEASON_DATES.items()}


# ---------------------------------------------------------------------------
# Shared: groups, reading the curve, pooling
# ---------------------------------------------------------------------------


def _chains(curve: pd.DataFrame) -> dict[tuple[str, str, int], np.ndarray]:
    """`(level, group, wave) → the curve array in week order`."""
    if curve.empty:
        return {}
    s = curve.sort_values("week")
    return {(d, str(g), int(wv)): x["multiplier"].to_numpy(dtype=float)
            for (d, g, wv), x in s.groupby(["level", "group", "wave"], sort=False)}


def _read(chain: dict, sub: str, cat: str, wave: int) -> np.ndarray:
    """The consumer's fallback chain (`Learnt.life_cycle_curve`): subcategory, category, line, a flat 1."""
    for level, group in (("subcategory", sub), ("category", cat), ("line", markdown_constants.LINE)):
        d = chain.get((level, str(group), int(wave)))
        if d is not None:
            return d
    return np.ones(1)


def _week_mean(series: np.ndarray, span: tuple[int, int]) -> float:
    """The curve mean over the weeks `[start, end)`; beyond the last week the last value (`life_cycle_rate`)."""
    start, end = span
    if end <= start:
        raise ValueError(f"empty phase range {span}")
    return float(np.mean(series[np.clip(np.arange(start, end), 0, len(series) - 1)]))


def _ratio_of(series: np.ndarray, phases: Phases) -> tuple[float, float]:
    window = _week_mean(series, phases.window)
    return _week_mean(series, phases.phase1) / window, _week_mean(series, phases.phase2) / window


@dataclass(frozen=True)
class _Group:
    sub: str
    cat: str
    wave: int
    w: np.ndarray          # group-week λ0 (weeks 0..T-1; 0 if none)
    phases: Phases
    t: np.ndarray          # the true curve
    c: np.ndarray          # the forecast curve (as the consumer reads it)

    @property
    def window_weight(self) -> float:
        return float(self.w[self.phases.window[0]:self.phases.window[1]].sum())


def _phases(e: referee.Trend, phases: dict | None) -> dict:
    if phases is not None:
        return phases
    season = e.info.get("season")
    if season not in PHASES:
        raise ValueError(f"phase weeks undefined: season {season!r}; give `phases` ({sorted(PHASES)} built in)")
    return PHASES[season]


def _weights(e: referee.Trend) -> dict[tuple[str, str, int], np.ndarray]:
    t = e.table
    y = (t.assign(subcategory=t["subcategory"].astype(str), category=t["category"].astype(str))
         .groupby(["subcategory", "category", "wave", "week"], observed=True)["lam0"].sum())
    out = {}
    for (sub, cat, wave), s in y.groupby(level=[0, 1, 2], observed=True):
        w = np.zeros(int(s.index.get_level_values(3).max()) + 1)
        w[s.index.get_level_values(3).to_numpy()] = s.to_numpy()
        out[(sub, cat, int(wave))] = w
    return out


def _group_key(k: tuple[str, str, int]) -> tuple:
    """The canonical (Turkish) order of a (subcategory, category, wave) group."""
    return ordering.key("subcategory", k[0]), ordering.key("category", k[1]), k[2]


def _groups(curve: pd.DataFrame, e: referee.Trend, phases: dict | None, actual: pd.DataFrame | None) -> list[_Group]:
    season = e.info.get("season", "")
    phase_table = _phases(e, phases)
    actual = actual if actual is not None else referee.true_curve(e, season[:2])
    t_chain, c_chain = _chains(actual), _chains(curve)
    groups = []
    for (sub, cat, wave), w in sorted(_weights(e).items(), key=lambda kv: _group_key(kv[0])):
        if wave not in phase_table:
            raise ValueError(f"phase undefined: wave {wave} (defined: {sorted(phase_table)})")
        groups.append(_Group(sub, cat, wave, w, phase_table[wave],
                             _read(t_chain, sub, cat, wave), _read(c_chain, sub, cat, wave)))
    return groups


def _subcategories(groups: list[_Group]) -> list[str]:
    """The groups' subcategories in canonical order (`sorted({g.sub})` of the Turkish code)."""
    return ordering.sort_values({g.sub for g in groups}, "subcategory")


def _pooled_ratio(groups: list[_Group], series: list[np.ndarray]) -> tuple[float, float] | None:
    """The window-λ0-weighted pooled ratio (phase 1, phase 2); a group with no demand in the window has no ratio."""
    num, den = np.zeros(2), 0.0
    for g, s in zip(groups, series):
        if g.window_weight > 0:
            num += g.window_weight * np.array(_ratio_of(s, g.phases))
            den += g.window_weight
    return None if den == 0 else (float(num[0] / den), float(num[1] / den))


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


def _separate_and_pooled(groups: list[_Group]) -> dict:
    """WAPE and the phase numbers for a set of groups (the waves are pooled in this set)."""
    num = log_num = measured = total = 0.0
    for g in groups:
        n = min(len(g.t), len(g.w))
        w = g.w[:n]
        h = np.arange(n)
        ratio = g.c[np.clip(h, 0, len(g.c) - 1)] / g.t[:n]
        num += float((w * np.abs(ratio - 1)).sum())
        log_num += float((w * np.abs(np.log(ratio))).sum())
        measured += float(w.sum())
        total += float(g.w.sum())
    out = {"wape": num / measured if measured > 0 else None,
           "symmetric_wape": log_num / measured if measured > 0 else None, "lam0": total}
    t = _pooled_ratio(groups, [g.t for g in groups])
    c = _pooled_ratio(groups, [g.c for g in groups])
    for i, name in enumerate(("phase1_window", "phase2_window")):
        out[name] = {"forecast": None if c is None else c[i], "actual": None if t is None else t[i]}
    out["trend_bias"] = {name: None if c is None else c[i] / t[i]
                         for i, name in enumerate(("phase1", "phase2"))}
    return out


def _weekly(groups: list[_Group], tail_week: int) -> tuple[dict, dict, float, float]:
    """The unweighted breakdown per week, the tail row, the measured and the total weight."""
    rows = []                                 # (week, c÷t, w)
    total = 0.0
    for g in groups:
        total += float(g.w.sum())
        for h in range(min(len(g.t), len(g.w))):
            if g.w[h] > 0:
                rows.append((h, float(g.c[min(h, len(g.c) - 1)] / g.t[h]), float(g.w[h])))
    if not rows:
        return {}, {"start": tail_week, "n": 0}, 0.0, total
    k = pd.DataFrame(rows, columns=["week", "ratio", "w"])
    k["abs"] = (k["ratio"] - 1).abs()
    measured = float(k["w"].sum())

    def summary(x: pd.DataFrame) -> dict:
        return {"n": int(len(x)), "median": float(x["ratio"].median()), "mean_abs": float(x["abs"].mean()),
                "weighted_abs": float((x["w"] * x["abs"]).sum() / x["w"].sum()),
                "weight_share": float(x["w"].sum() / total)}

    weekly = {int(h): summary(x) for h, x in k.groupby("week")}
    tail = k[k["week"] >= tail_week]
    tail_summary = {"start": int(tail_week), **(summary(tail) if len(tail) else {"n": 0})}
    return weekly, tail_summary, measured, total


def accuracy(curve: pd.DataFrame, e: referee.Trend, phases: dict | None = None,
             tail_week: int = TAIL_WEEK, actual: pd.DataFrame | None = None) -> dict:
    """A curve arm's accuracy (module note). `curve`: a table in the `Learnt.life_cycle` schema; `e`:
    `referee.trend`.

    Keys (all plain Python numbers/dicts): `wape`, `phase1_window` / `phase2_window` (`{forecast,
    actual}`), `trend_bias` (`{phase1, phase2}` forecast ÷ actual), `lam0` (the set's total λ0), `weight`
    (in the `sub` rows the λ0 share), `sub` (subcategory → the same keys, waves pooled), `weekly` (week →
    the unweighted breakdown), `tail` (`tail_week` and later, unweighted) and `coverage`
    (`measured_weight_share`)."""
    groups = _groups(curve, e, phases, actual)
    pooled = _separate_and_pooled(groups)
    sub = {}
    total_w = pooled["lam0"]
    for name in _subcategories(groups):
        o = _separate_and_pooled([g for g in groups if g.sub == name])
        o["weight"] = o["lam0"] / total_w
        sub[name] = o
    weekly, tail, measured, total = _weekly(groups, tail_week)
    return {**pooled, "sub": sub, "weekly": weekly, "tail": tail,
            "coverage": {"measured_weight_share": measured / total if total > 0 else None}}


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def _step_curves(e: referee.Trend) -> list[pd.DataFrame]:
    """The curves of the partial products `s_1 … s_6` (module note); `s_6` is checked against `lam0_trend`."""
    t = e.table
    product = np.ones(len(t))
    columns = {}
    for k, name in enumerate(COMPONENT_ORDER, start=1):
        product = product * t[name].to_numpy(dtype=float)
        columns[f"s{k}"] = t["days"].to_numpy(dtype=float) * product
    s6, target = columns[f"s{len(COMPONENT_ORDER)}"], t["lam0_trend"].to_numpy(dtype=float)
    if not np.allclose(s6, target, rtol=MATCH_RTOL, atol=1e-12):
        i = int(np.argmax(np.abs(s6 - target)))
        raise ValueError(f"the components' product does not match lam0_trend: row {i}, product {s6[i]!r}, "
                         f"lam0_trend {target[i]!r}")
    season_type = e.info["season"][:2]
    extended = replace(e, table=t.assign(**columns))
    return [referee.true_curve(extended, season_type, column=name) for name in columns]


def _phase_decompose(groups: list[_Group], ladder: list[list[np.ndarray]], i: int) -> dict:
    """For one phase (`i` = 0, 1) the pooled step ratios, the component ratios and the log shares.
    `ladder[k][g]`: the array of the `s_(k+1)` curve for group `g`."""
    def pool(series):
        o = _pooled_ratio(groups, series)
        return None if o is None else o[i]

    step = [1.0] + [pool(s) for s in ladder]
    forecast = pool([g.c for g in groups])
    if forecast is None or any(b is None for b in step):
        return {"actual": None, "forecast": None, "bias": None, "components": None,
                "log_share": None, "non_life": None}
    r = {name: step[k + 1] / step[k] for k, name in enumerate(COMPONENT_ORDER)}
    actual = step[-1]
    # the log shares of the fall; if the true ratio is 1 (no fall) the share is undefined
    log_share = None if actual == 1.0 else {name: math.log(v) / math.log(actual) for name, v in r.items()}
    non_life = actual / (r[_LIFE] * r["static"])
    return {"actual": actual, "forecast": forecast, "bias": forecast / actual, "components": r,
            "log_share": log_share, "non_life": non_life}


def decompose(curve: pd.DataFrame, e: referee.Trend, phases: dict | None = None) -> dict:
    """The error's components (module note): `phase1` / `phase2` (pooled) and `sub[subcategory][phase]`;
    each `actual`, `forecast`, `bias`, `components` (six step ratios; their product is `actual`),
    `log_share` (summing to 1) and `non_life`; the last three are the truth's make-up and do not depend on
    the arm (module note). The products are **exact** (no residual term); on a broken table `ValueError`."""
    curves = _step_curves(e)
    groups = _groups(curve, e, phases, curves[-1])          # the s_6 curve = the `lam0_trend` chain = the true curve
    steps = [_chains(c) for c in curves]
    ladder = [[_read(z, g.sub, g.cat, g.wave) for g in groups] for z in steps]

    def group_set(selection: list[int]) -> dict:
        gs = [groups[j] for j in selection]
        return {ph: _phase_decompose(gs, [[s[j] for j in selection] for s in ladder], i)
                for i, ph in enumerate(("phase1", "phase2"))}

    out = group_set(list(range(len(groups))))
    out["sub"] = {name: group_set([j for j, g in enumerate(groups) if g.sub == name])
                  for name in _subcategories(groups)}
    return out


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

_GAPS = {"e3_minus_e1": "E3", "e2a_minus_e1": "E2a", "e2b_minus_e1": "E2b"}


def _sign(x: float) -> str:
    return "+" if x > 0 else "-" if x < 0 else "0"


def _gaps(given: dict, name: str) -> dict:
    """`{arm: {path: value}}` → the arm − E1 gaps (path median, direction count, path gaps)."""
    missing = [k for k in ARMS if k not in given]
    if missing:
        raise ValueError(f"{name}: no {missing} arm (the money grid is {ARMS})")
    extra = [k for k in given if k not in ARMS]
    if extra:
        raise ValueError(f"{name}: unknown arm {extra} (the money grid is {ARMS})")
    paths = set(given["E1"])
    for k in ARMS:
        if set(given[k]) != paths:
            raise ValueError(f"{name}: the paths of arm {k} are not E1's: {sorted(given[k])} ≠ {sorted(paths)}")
        if not all(math.isfinite(v) for v in given[k].values()):
            raise ValueError(f"{name}: a non-finite value in arm {k}")
    out = {}
    for key, arm in _GAPS.items():
        gap = {int(p): float(given[arm][p] - given["E1"][p]) for p in sorted(paths)}
        median = float(np.median(list(gap.values())))
        direction = _sign(median)
        out[key] = {"median": median, "path_gaps": gap, "direction": direction,
                    "direction_count": sum(_sign(v) == direction for v in gap.values()), "path_count": len(gap)}
    return out


def cost(contribution: dict[str, dict[int, float]], side_effects: dict[str, dict[int, float]] | None = None) -> dict:
    """A season's money cost (module note). `contribution`: `{arm: {path: opt's season contribution}}`, the
    arms `ARMS`; `side_effects` (optional): in the same form the revenue flowing to options outside the
    test. `e3_minus_e1` is the headline; `side_effects` is a separate key (`None` if not given) and does not
    mix into the headline numbers in any way."""
    out = _gaps(contribution, "contribution")
    out["side_effects"] = None if side_effects is None else _gaps(side_effects, "side_effects")
    return out
