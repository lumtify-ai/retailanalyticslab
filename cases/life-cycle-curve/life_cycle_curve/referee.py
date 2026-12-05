"""The referee: the hidden truth's trend and the oracle curve (spec §0.2 F1/F2/F6, K2, K4, §3.3).

On the measurement side: it reads the world's hidden fields (the generator's demand rate and hidden
demand) on purpose. The decision modules (`curve`, `exposure`) cannot import it (`tests/test_leak.py`).
The oracle comes from this module: the accuracy reference (the ceiling) and the money arm's injected curve
(E3) come from the same table.

**Method** (`broken-size-transfer/forecast-diagnosis.md` §1): the world is loaded once, for every cell and
day of the test season the engine's own `lam.gun(d)` value (λ0 without price) is taken and split into the
engine's multipliers. The decomposition is **multiplicative and exact**, there is no residual term:

    lam0 = days × static × life × drift × seasonal × store_day × cannibalisation × calendar_day

In a (cell, week from launch) row the days' multipliers are multiplied one by one and summed
(`s_k = Σ_day p_1···p_k`) and a component is defined as a **conditional mean**: `static = s_1 ÷ days`,
every later component `s_k ÷ s_(k-1)`. This telescopes: the product equals `s_7`, and `s_7` is the sum of
the engine's `lam.gun(d)`. The order is `static, life, drift, seasonal, store_day, cannibalisation,
calendar_day`; every component is a mean weighted by the ones before it (not a product of means), so
summing `s_k` over cells and taking the components again with the same ratios is exact too:
`s_k = days × Π_(j≤k) component_j` (`lam0_trend = s_6`).

The components are the multipliers in the engine's `Lambda.gun` (`perakende_veri/v4/talep.py`): `static` =
`statik_sezon[sezon_gun[d]]` (the cell scale), `life` = `yasam_egrisi`, `drift` = drift × option surprise,
`seasonal` = the seasonality table (climate × subcategory/line), `store_day` = the store-day multiplier
**with the weekday and special-day multiplier taken out** (year growth, the tourist season, opening
maturity, the refit/closing shift stay), `cannibalisation`, `calendar_day` = weekday × (Black Friday |
holiday) multiplier (for ONL the weekday mean × Black Friday).

**Trend, K4.** The curve Markdown calendar learns divides the sales by the character (weekday × special day
× price) and the forecast multiplies the character back separately (`markdown_calendar/forecast.py`); so
the size the curve must carry is every time trend OUTSIDE the character: life × seasonal × calendar (year
growth, tourist season, maturity) × drift × cannibalisation. Store-day and cannibalisation are not left
out; only `calendar_day` is (the column `lam0_trend = lam0 ÷ calendar_day`). If the character also entered
the curve, E3 would count Black Friday and holiday weeks twice and the ceiling would be wrong. The whole
`lam0` (character included) stays in the table; `true_curve(column="lam0")` can use it too.

**Undefined cell-days** (spec §6): a closed store day (`store_day = 0`: before opening, after closing, a
refit) and a day before the launch drop out of the measurement; their counts are in `Trend.info`. Before
the launch means the cell-days from the season's earliest launch to the option's own launch.

**Wave** (F3): in the truth τ is drawn once per subcategory, there is no wave dimension; the wave only
changes the launch day and the calendar alignment. `true_curve` sums the waves weighted by λ0.

**One world, independent of the path:** λ does not depend on the path's customer flow (the same assumption
as Markdown calendar's `GamePath.oracle_input`); so the `trend` cache is not split by path, the five paths
share the same file. The cache is under `setup.output/referee/`; the key carries the code digest, the
season and the scale.

The hidden fields are the generator's own, behind the engine's `World.native` door, in the generator's
(Turkish) API names: they are read here only (`_hidden`, `_life_cycle_days`, `_day_character`).
"""

import hashlib
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine
from markdown_calendar import constants, game, source
from markdown_calendar import referee as markdown_referee
from markdown_calendar.learning import LIFE_LEVELS
from perakende_veri.v4 import sabitler as v4_constants
from perakende_veri.v4 import talep as v4_demand

from life_cycle_curve import constants as case_constants
from life_cycle_curve import environment as environment_module
from life_cycle_curve import ordering

# The telescope order (module note); the product `days × Π component` = lam0
COMPONENTS = ("static", "life", "drift", "seasonal", "store_day", "cannibalisation", "calendar_day")
# Trend = every component but the character (the last one)
TREND_COMPONENTS = COMPONENTS[:-1]
ID_COLUMNS = ["cell", "store_id", "product_id", "option_id", "wave", "subcategory", "category",
              "week", "days"]
COLUMNS = ID_COLUMNS + ["lam0", "lam0_trend", *COMPONENTS]
LIFE_COLUMNS = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]

# The relative bound on the gap between the value computed from `Lambda.gun(d)`'s own multipliers and it
MATCH_RTOL = 1e-9


@dataclass(frozen=True, eq=False)
class Trend:
    """A test season's true trend (Ruling B4). `table`: cell × week from launch (module note); `info`:
    counters, among them the undefined cell-days dropped from the measurement: `closed_cell_days`,
    `pre_launch_cell_days`, `dropped_cell_days` (their sum), `measured_cell_days`."""

    table: pd.DataFrame
    info: dict


def _hidden(w):
    """The generator's hidden fields (module note): (λ, hidden demand, the native options frame)."""
    n = w.native
    return n.lam, n.gizli_talep, n.optionlar


def _life_cycle_days(native_options, hidden_demand: dict, n_days: int) -> np.ndarray:
    """The generator's true life-cycle multiplier `[N_DAYS, O]` (`talep.yasam_egrisi`)."""
    return v4_demand.yasam_egrisi(native_options, hidden_demand["tau_oynama"], n_gun=n_days)


def _drift_days(hidden_demand: dict) -> np.ndarray:
    """Drift × option surprise `[N_DAYS, O]`."""
    return (np.asarray(hidden_demand["suruklenme"], dtype=float)
            * np.asarray(hidden_demand["surpriz"], dtype=float)[None, :])


def _day_character(calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The day's character multiplier `[N_DAYS]`: (physical, ONL) — the weekday × special-day part of the
    store-day multiplier. Year growth, the tourist season and maturity are not here (they are part of the
    trend)."""
    weekday = np.asarray(v4_constants.HAFTA_GUNU_CARPANI, dtype=float)[pd.DatetimeIndex(calendar["date"]).weekday]
    bf = calendar["is_black_friday"].to_numpy(dtype=bool)
    holiday = calendar["is_holiday"].to_numpy(dtype=bool)
    physical = weekday * np.where(bf, v4_constants.BLACK_FRIDAY_CARPANI,
                                  np.where(holiday, v4_constants.TATIL_CARPANI, 1.0))
    online = float(np.mean(v4_constants.HAFTA_GUNU_CARPANI)) * np.where(bf, v4_constants.BLACK_FRIDAY_CARPANI, 1.0)
    return physical, online


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """`num ÷ den`; 1 where the denominator is 0 (the product of a row zeroed before it is zero anyway)."""
    return np.divide(num, den, out=np.ones_like(num, dtype=float), where=den > 0)


def compute(w, season: str) -> Trend:
    """The true trend for `season`'s test options (module note). `w` is the world (the engine's English
    `World` or an object with the same fields); it is heavy, the caller caches it (`trend`)."""
    opt = w.options
    lam, hidden_demand, native_options = _hidden(w)
    idx = source.season_options(opt, season)
    if idx.size == 0:
        raise ValueError(f"no Collection option in season {season!r}")
    cell = markdown_referee.oracle_cells(w, idx)
    co = np.asarray(w.cell_option, dtype=np.int64)[cell]
    cs = np.asarray(w.cell_store, dtype=np.int64)[cell]
    ck = np.asarray(w.cell_sku, dtype=np.int64)[cell]
    n_days = lam.gun_sayisi
    launch = opt["launch_day"].to_numpy(dtype=np.int64)[co]
    exit_ = opt["exit_day"].to_numpy(dtype=np.int64)[co]
    if exit_.max() > n_days:
        raise ValueError(f"{season}: the exit is outside the world's day range ({int(exit_.max())} > {n_days})")
    n = len(cell)
    n_weeks = int((exit_ - launch).max() + 6) // 7

    life_days = _life_cycle_days(native_options, hidden_demand, n_days)          # [N_DAYS, O]
    drift_days = _drift_days(hidden_demand)
    character_physical, character_online = _day_character(w.calendar)
    onl = (w.stores["type"].astype(str).to_numpy() == "Online")[cs]
    climate = np.asarray(lam.magaza_iklim, dtype=np.int64)[cs]
    option_seasonal = np.asarray(lam.option_mevsim, dtype=np.int64)[co]

    day_count = np.zeros((n, n_weeks), dtype=np.int32)
    total = np.zeros((7, n, n_weeks))       # s_1..s_7 (the telescope's partial sums)
    engine_lam0 = np.zeros((n, n_weeks))
    closed = before = 0

    for d in range(int(launch.min()), int(exit_.max())):
        started = d >= launch
        before += int((~started).sum())
        active = started & (d < exit_)
        sd = np.asarray(lam.magaza_gun[d], dtype=float)[cs]
        open_ = sd > 0
        closed += int((active & ~open_).sum())
        i = np.flatnonzero(active & open_)
        if i.size == 0:
            continue
        character = np.where(onl, character_online[d], character_physical[d])
        p = np.asarray(lam.statik_sezon[lam.sezon_gun[d]], dtype=float)[cell]             # static
        multipliers = (life_days[d][co],                                                     # life
                       drift_days[d][co],                                                    # drift
                       np.asarray(lam.mevsim_tablosu[d], dtype=float)[climate, option_seasonal],
                       sd / character,                                                       # store_day
                       np.asarray(lam.kanib(d), dtype=float)[cell],                          # cannibalisation
                       character)                                                            # calendar_day
        partial = [p]
        for c in multipliers:
            partial.append(partial[-1] * c)
        engine_day = np.asarray(lam.gun(d), dtype=float)[cell]
        if not np.allclose(partial[-1][i], engine_day[i], rtol=MATCH_RTOL, atol=1e-12):
            k = i[np.argmax(np.abs(partial[-1][i] - engine_day[i]))]
            raise RuntimeError(f"the decomposition does not match the engine's λ: day {d}, cell {int(cell[k])}: "
                               f"components {partial[-1][k]!r}, engine {engine_day[k]!r}")
        wk = (d - launch[i]) // 7
        day_count[i, wk] += 1
        engine_lam0[i, wk] += engine_day[i]
        for k, s in enumerate(partial):
            total[k, i, wk] += s[i]

    h, k = np.nonzero(day_count > 0)          # row = (cell, week), in cell order
    days = day_count[h, k].astype(np.int64)
    s = total[:, h, k]
    component = [s[0] / days] + [_divide(s[j], s[j - 1]) for j in range(1, 7)]
    u = w.products
    table = pd.DataFrame({
        "cell": cell[h],
        "store_id": pd.Categorical(w.stores["store_id"].astype(str).to_numpy()[cs[h]]),
        "product_id": pd.Categorical(u["product_id"].astype(str).to_numpy()[ck[h]]),
        "option_id": pd.Categorical(opt["option_id"].astype(str).to_numpy()[co[h]]),
        "wave": opt["wave"].to_numpy(dtype=np.int64)[co[h]],
        "subcategory": pd.Categorical(opt["subcategory"].astype(str).to_numpy()[co[h]]),
        "category": pd.Categorical(opt["category"].astype(str).to_numpy()[co[h]]),
        "week": k.astype(np.int64),
        "days": days,
        "lam0": engine_lam0[h, k],
        "lam0_trend": s[5],
        **dict(zip(COMPONENTS, component)),
    })[COLUMNS]
    info = {"season": season, "cells": int(n), "cell_weeks": int(len(table)),
            "measured_cell_days": int(days.sum()), "closed_cell_days": int(closed),
            "pre_launch_cell_days": int(before), "dropped_cell_days": int(closed + before)}
    return Trend(table, info)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _key(setup: game.Setup, season: str) -> str:
    """The cache key: the digest of the world + shared code (`engine.code_digest`), this module, the
    Markdown calendar functions that fix the test option set and the cell set, the season and the scale.
    The path is not in the key (module note)."""
    digest = hashlib.sha256()
    for part in (engine.code_digest(), Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n"),
                 inspect.getsource(markdown_referee.oracle_cells), inspect.getsource(source.season_options),
                 season, setup.scale):
        digest.update(part.encode("utf-8") + b"\0")
    return digest.hexdigest()[:16]


def _write(e: Trend, folder: Path, name: str) -> None:
    """First to a temporary file, then by replacing (no half-written file stays in the cache)."""
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f".{name}.{os.getpid()}.writing"
    e.table.to_parquet(temp.with_suffix(".parquet"), index=False)
    temp.with_suffix(".json").write_text(json.dumps(e.info, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temp.with_suffix(".json"), folder / f"{name}.json")
    os.replace(temp.with_suffix(".parquet"), folder / f"{name}.parquet")


def _read(folder: Path, name: str) -> Trend | None:
    path_p, path_j = folder / f"{name}.parquet", folder / f"{name}.json"
    if not (path_p.exists() and path_j.exists()):
        return None
    try:
        return Trend(pd.read_parquet(path_p), json.loads(path_j.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None          # a broken or half-written file: computed again


def trend(path: int, season: str, setup: game.Setup | None = None) -> Trend:
    """The true trend of the test season `season` (cell × week from launch, module note); cached.

    The world is the path's world (`game.GamePath(path, setup).w`); it does not depend on the path (module
    note). The first call loads the world (FULL: ~25 s) and walks the days; later calls read from
    `setup.output/referee/`."""
    if int(path) not in case_constants.PATHS:
        raise ValueError(f"the path must be one of {case_constants.PATHS}: {path!r}")
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"season {season!r} is not one of the measured test seasons: {constants.TEST_SEASONS}")
    setup = setup or environment_module.setup()
    folder = Path(setup.output) / "referee"
    name = f"trend_{season}_{_key(setup, season)}"
    e = _read(folder, name)
    if e is None:
        e = compute(game.GamePath(path, setup).w, season)
        _write(e, folder, name)
    return e


# ---------------------------------------------------------------------------
# The oracle curve
# ---------------------------------------------------------------------------


def true_curve(e: Trend, season_type: str, column: str = "lam0_trend") -> pd.DataFrame:
    """The true curve in the `Learnt.life_cycle` schema: `season_type, level, group, wave, week,
    multiplier, source`.

    The same structure as Markdown calendar's chain: `multiplier(0) = 1`, `multiplier(h+1) = multiplier(h) ×
    link(h)`, `link(h)` is the ratio of the sums of the daily rates (`column ÷ days`) over the cells defined
    in both consecutive weeks, the cell weight `min(days_h, days_h+1)`. Summing the rates is λ0 weighting.
    `column` defaults to the trend (K4, module note); `"lam0"` is the whole λ0, character included (in
    partial weeks the weekday mix shifts the ratio).

    The waves are pooled (F2/F3): a group's link is computed once from the cells of every wave and the same
    curve is written to every wave of the group (the consumer asks for `(group, wave)`). The levels are
    `LIFE_LEVELS`; `source` is the curve's own level (no fallback chain needed). The curve ends at the last
    week whose link can be built. The groups come in the canonical order of their labels (`ordering`)."""
    t = e.table
    flow = pd.DataFrame({"cell": t["cell"].to_numpy(), "week": t["week"].to_numpy(),
                         "wave": t["wave"].to_numpy(),
                         "subcategory": t["subcategory"].astype(str).to_numpy(),
                         "category": t["category"].astype(str).to_numpy(), "line": constants.LINE,
                         "rate": (t[column] / t["days"]).to_numpy(), "days": t["days"].to_numpy()})
    before = flow.rename(columns={"rate": "rate_0", "days": "days_0"})
    after = (flow[["cell", "week", "rate", "days"]].assign(week=lambda x: x["week"] - 1)
             .rename(columns={"rate": "rate_1", "days": "days_1"}))
    link = before.merge(after, on=["cell", "week"], how="inner")
    m = np.minimum(link["days_0"].to_numpy(), link["days_1"].to_numpy())
    link["num"], link["den"] = m * link["rate_1"].to_numpy(), m * link["rate_0"].to_numpy()

    rows = []
    for level in LIFE_LEVELS:
        total = link.groupby([level, "week"])[["num", "den"]].sum()
        ok = (total["num"] > 0) & (total["den"] > 0)
        links = (total["num"] / total["den"])[ok].to_dict()          # (group, week) -> link
        waves_of = flow.groupby(level)["wave"].unique()
        for group in ordering.sort_values(waves_of.index, ordering.LEVEL_KINDS[level]):
            waves = waves_of[group]
            value, curve_ = 1.0, [(0, 1.0)]
            while (group, len(curve_) - 1) in links:
                value *= links[(group, len(curve_) - 1)]
                curve_.append((len(curve_), value))
            for wv in sorted(int(x) for x in waves):
                rows += [(season_type, level, str(group), wv, h, v, level) for h, v in curve_]
    y = pd.DataFrame(rows, columns=LIFE_COLUMNS)
    y["wave"] = y["wave"].astype(np.int64)
    y["week"] = y["week"].astype(np.int64)
    return y


def e3_oracle(path: int, season: str, setup: game.Setup | None = None) -> pd.DataFrame:
    """E3: the oracle curve, the table to inject in place of `Learnt.life_cycle` (`true_curve(trend(...))`)."""
    return true_curve(trend(path, season, setup), season[:2])
