"""Arms: the initial allocation arms injected into the engine, the `ros` replenishment and
the fixed-schedule replayers (spec §0/9, §0/10, §0/14, §3.3, §3.5).

    arm = LookalikeArm(lumoda("initial_allocation"), cmap, Settings(hold=0.15), index=index)
    r = run(arm, name="lookalike", parameters={...})
    clip_table(r)                # must be empty on the game options (the arms fit U)

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee (`tests/test_leak.py`); it reads only the
`View` and the world's public fields. Lumoda's rules (`base`) and the learnt objects
(index, forecaster, schedule, measured early demand) are given from outside.

**Initial allocation arms** (`InitialAllocationArm(base, cmap, settings)`; the engine's
`initial_allocation(view, o) -> [M] packs` hook). If the option is not a `LINE` option of
`Settings.season` the arm returns `base(view, o)` unchanged (it hands over to Lumoda).
Otherwise:

    candidate = apportion.candidate_mask(view, o)       Lumoda's candidate set
    U         = apportion.upper_bound(view, o)          the shippable upper bound (packs)
    total     = ⌊U × (1 − t)⌋                           t: `Settings.hold` (the option's under uncertainty)
    share, cap = the arm's `_share`;  apportion(total, share, candidate, cap, min_display)

If no candidate store has a positive share (e.g. the measured demand is 0 everywhere) the
share is equal (Lumoda's fallback; `fallback` in the log). The total the arms ship never
exceeds `U`; so the engine's clipping (`paketleri_sigdir`) never comes into play for the
arms (`engine.clip_table`, test).

    lumoda_hold  share = Lumoda's packs. With t = 0 and U ≥ Lumoda's total, Lumoda's
                 output UNCHANGED (store by store); otherwise Lumoda's packs are scaled to
                 ⌊U(1−t)⌋ by largest remainder. It is Lumoda's rule: no cap and no minimum
                 display (`Settings.cap` and `Settings.min_display` have no effect here)
    equal        share = 1 for every candidate (plain "equal for all"); no cap (spec §0/14)
    lookalike    share = the lookalike index (`lookalike.LookalikeIndex`); cap = the
                 absolute forecast
    forecast     share = the LightGBM early demand forecast (`forecast.Forecaster`); cap =
                 the forecast
    oracle       share = the measured early primary demand (`early_demand[(option_id,
                 store_id)]`, another run's measurement; spec §3.3/5, Ruling R4); no cap
    uncertainty  share and cap from the base arm; t per option (`t_o[option_id]`, Task 7)

Coverage cap (`Settings.cap`, lookalike and forecast only): at most
⌈forecast early demand × `CAP_COVERAGE` ÷ pack units⌉ packs per store, at least 1; a store
without a forecast (lookalike: no candidate has a history, the absolute forecast is NaN)
is uncapped (`UNCAPPED`). The arms' effective settings (fields without effect written as
off) enter `parameters()`.

**Log** (`log_table()`, the engine's `logs["initial_allocation"]`). The `engine.Recorder`
form (`day`, `arg0` = option, `index` = store, `value` = packs; `clip_table` reads it) plus
columns per decision: `arm` (the arm's own decision?), `U`, `total`, `t`, `level` (the
lookalike's hierarchy level; −1 otherwise), `at_cap` (the number of stores with a cap
applied whose packs equal their cap; it also counts a store that would get that many even
without the cap, so it is wider than "the cap binding"), `fallback`. In the arm's own
decision every candidate store is a row (0 packs too); an own decision without any
candidate store is a single sentinel row (`index = −1`, `value = 0`, the decision columns
filled; `engine.clip_table` drops the `index < 0` rows). In a decision handed over to
Lumoda only the stores that get packs (`arm = False`, decision columns −1 / NaN).

**One arm object per run.** The log is empty when the object is built. The engine calls
`attach` only in runs where a Lumoda recorder remains (the log is reset there too); in the
(fixed-schedule) run where initial allocation, RPT and markdown are all injected it does
not. So the object must not be reused: on a second run the day goes back and it raises
`RuntimeError`.

**`ros` replenishment** (`RosReplenishment(base, cmap, season)`, spec §3.5). In the `LINE`
cells of `season`, whose initial allocation is done (`initial_allocation_day < day`),
physical (not ONL, not an outlet transfer cell), in a store open today:

    rate    = sales of the last `ROS_HISTORY_DAYS` days ÷ the in-stock days among them (censoring-adjusted)
    request = max(⌈rate × ROS_TARGET_DAYS⌉ − stock − in transit, 0)

If the window has no in-stock day (the cell has been empty for two weeks; the rate is
unknown) the rate is taken from the in-stock days since the option's initial allocation
(Ruling R16); a cell with no in-stock day at all does not request. The game cells' others
get 0 (the engine zeroes them anyway); the other cells `base(view)`.

**Fixed schedule** (`ScheduledRPT`, `ScheduledMarkdown`; spec §0/10). `schedule` is
`engine.schedule(run)`. On `options` it replays the recorded decision, on the others the
decision of `base`:

    ScheduledRPT       the day's record (`schedule.rpt_on`: zero units and SKU arrays are
                       kept); a day without a record means no RPT for these options
    ScheduledMarkdown  the day's recorded [O, 3] rate (`schedule.markdown_on`). The schedule
                       keeps only the days with a non-zero rate, and the call days do not
                       depend on the policy (Mondays + the season's markdown days): a call day
                       without a record is a day on which every rate was 0 in the source run,
                       these options get 0 (= that day's recorded rate; since a markdown rate
                       never goes back down, the same as "the last recorded rate")
"""

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from initial_allocation import constants, forecast, learning
from initial_allocation.apportion import UNCAPPED, apportion, candidate_mask, pack_units, upper_bound

ARMS = {"lumoda_hold", "equal", "lookalike", "forecast", "oracle", "uncertainty"}
LOG_COLUMNS = ["day", "arg0", "index", "value", "arm", "U", "total", "t", "level",
               "at_cap", "fallback"]
_DIGITS = 9    # rounding that removes floating-point noise (⌊U(1−t)⌋, ⌈forecast ÷ pack⌉)


def _floor(x) -> np.ndarray:
    return np.floor(np.round(np.asarray(x, dtype=float), _DIGITS)).astype(np.int64)


def _ceil(x) -> np.ndarray:
    return np.ceil(np.round(np.asarray(x, dtype=float), _DIGITS)).astype(np.int64)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Settings:
    """The settings of an initial allocation arm (they enter `parameters()`).

    season       the season the arm decides (its `LINE` options); the other options Lumoda
    hold         the share held back in the DC, t ∈ [0, 1): ⌊U × (1 − t)⌋ packs are shipped
    cap          the coverage cap (active only in the lookalike and forecast arms)
    min_display  a candidate store with a share gets at least 1 pack or none (`apportion`;
                 no effect in lumoda_hold)"""

    season: str = constants.GAME_SEASON
    hold: float = 0.0
    cap: bool = True
    min_display: bool = True

    def __post_init__(self):
        t = float(self.hold)
        if not 0.0 <= t < 1.0:
            raise ValueError(f"hold must be in [0, 1): {self.hold}")
        object.__setattr__(self, "hold", t)


# ---------------------------------------------------------------------------
# Initial allocation arms
# ---------------------------------------------------------------------------


class InitialAllocationArm:
    """The common frame (module note). A subclass gives `_share(view, o, candidate) ->
    (share [M], cap [M] | None, level)`; `cap` is a number of packs (`UNCAPPED` = none for
    that store)."""

    name = ""
    CAPPABLE = False        # can the coverage cap be active in this arm (with Settings.cap)
    MIN_DISPLAY = True      # can the minimum display be active in this arm (with Settings.min_display)

    def __init__(self, base, cmap, settings: Settings | None = None):
        self.base = base
        self.cmap = cmap
        self.settings = Settings() if settings is None else settings
        self._log: list[dict] = []          # a new object per run (module note)

    # --- engine interface ---------------------------------------------------
    def attach(self, recorders: dict) -> None:
        """The engine calls it at the start of a run (in runs where a Lumoda recorder
        remains): the log is reset."""
        self._log = []

    def is_own(self, o: int) -> bool:
        """Is the option's decision this arm's (a `LINE` option of `Settings.season`)?"""
        return (str(self.cmap.option_season[o]) == self.settings.season
                and str(self.cmap.option_line[o]) == constants.LINE)

    @property
    def cap_active(self) -> bool:
        return self.CAPPABLE and self.settings.cap

    @property
    def min_display_active(self) -> bool:
        return self.MIN_DISPLAY and self.settings.min_display

    def effective_settings(self) -> dict:
        """The settings the arm really applies (fields without effect off)."""
        return {**dataclasses.asdict(self.settings), "cap": self.cap_active,
                "min_display": self.min_display_active}

    def parameters(self) -> dict:
        return {"arm": self.name, "settings": self.effective_settings()}

    def freeze(self) -> "InitialAllocationArm":
        """The arm with an identity fixed from content (the learnt inputs are frozen when
        built): itself."""
        return self

    def __call__(self, view, o) -> np.ndarray:
        o = int(o)
        if self._log and int(view.day) < self._log[-1]["day"]:
            raise RuntimeError(f"{type(self).__name__}: the day went back ({self._log[-1]['day']} → {view.day}); "
                               "the arm object is being used in a second run, give each run a new object")
        if not self.is_own(o):
            output = np.asarray(self.base(view, o), dtype=np.int64)
            self._log.append({"day": int(view.day), "o": o, "packs": output.copy(), "arm": False})
            return output
        candidate = candidate_mask(view, o, self.cmap)
        U = upper_bound(view, o, self.cmap)
        t = self._hold(view, o)
        total = int(_floor(U * (1.0 - t)))
        packs, cap, level, fallback = self._decision(view, o, candidate, U, t, total)
        packs = np.asarray(packs, dtype=np.int64)
        if cap is None:
            binding = 0
        else:
            binding = int((candidate & (cap < UNCAPPED) & (packs > 0) & (packs >= cap)).sum())
        self._log.append({"day": int(view.day), "o": o, "packs": packs.copy(), "arm": True,
                          "candidate": candidate.copy(), "U": int(U), "total": total, "t": float(t),
                          "level": int(level), "at_cap": binding, "fallback": bool(fallback)})
        return packs

    # --- the subclasses' hooks ----------------------------------------------
    def _hold(self, view, o: int) -> float:
        return self.settings.hold

    def _share(self, view, o: int, candidate: np.ndarray):
        raise NotImplementedError

    def _decision(self, view, o: int, candidate: np.ndarray, U: int, t: float, total: int):
        """(packs [M], applied cap [M] | None, level, equal fallback?)."""
        share, cap, level = self._share(view, o, candidate)
        share = np.where(candidate, np.asarray(share, dtype=float), 0.0)
        fallback = bool(candidate.any() and not (share > 0).any())
        if fallback:
            share = candidate.astype(float)
        cap = np.asarray(cap, dtype=np.int64) if (self.cap_active and cap is not None) else None
        packs = apportion(total, share, candidate, cap_packs=cap, min_display=self.min_display_active)
        return packs, cap, level, fallback

    def _coverage_cap(self, view, o: int, forecast_: np.ndarray) -> np.ndarray:
        """[M] packs: ⌈forecast × CAP_COVERAGE ÷ pack units⌉, at least 1; a NaN forecast
        `UNCAPPED`."""
        forecast_ = np.asarray(forecast_, dtype=float)
        known = np.isfinite(forecast_)
        cap = np.full(len(forecast_), UNCAPPED, dtype=np.int64)
        pk = pack_units(view.world, o)
        cap[known] = np.maximum(_ceil(np.maximum(forecast_[known], 0.0) * constants.CAP_COVERAGE / pk), 1)
        return cap

    # --- log -----------------------------------------------------------------
    def log_table(self) -> pd.DataFrame:
        """The form of the module note; without a log an empty table with the columns."""
        parts = []
        for e in self._log:
            p = e["packs"]
            if e["arm"]:
                m = np.flatnonzero(e["candidate"] | (p != 0))
                if not len(m):
                    m = np.array([-1])               # sentinel: no candidate, keep the decision summary
                extra = {c: e[c] for c in ("U", "total", "t", "level", "at_cap", "fallback")}
            else:
                m = np.flatnonzero(p)
                extra = {"U": -1, "total": -1, "t": np.nan, "level": -1, "at_cap": -1, "fallback": False}
            if not len(m):
                continue
            n = len(m)
            parts.append(pd.DataFrame({
                "day": np.full(n, e["day"], dtype=np.int64), "arg0": np.full(n, e["o"], dtype=np.int64),
                "index": m.astype(np.int64), "value": np.where(m >= 0, p[m], 0).astype(np.int64),
                "arm": np.full(n, e["arm"]),
                **{c: np.full(n, v) for c, v in extra.items()}}))
        if not parts:
            return pd.DataFrame({c: pd.Series(dtype=t) for c, t in zip(
                LOG_COLUMNS, ["int64"] * 4 + ["bool", "int64", "int64", "float64", "int64", "int64", "bool"])})
        df = pd.concat(parts, ignore_index=True)[LOG_COLUMNS]
        return df.astype({"U": np.int64, "total": np.int64, "t": np.float64, "level": np.int64,
                          "at_cap": np.int64, "arm": bool, "fallback": bool})


class LumodaHoldArm(InitialAllocationArm):
    """Lumoda's plan share, with t of it held back in the DC (module note)."""

    name = "lumoda_hold"
    CAPPABLE = False
    MIN_DISPLAY = False

    def _decision(self, view, o, candidate, U, t, total):
        lum = np.asarray(self.base(view, o), dtype=np.int64)
        if t == 0.0 and U >= int(lum.sum()):
            return lum.copy(), None, -1, False
        share = np.where(candidate, np.maximum(lum, 0), 0).astype(float)
        fallback = bool(candidate.any() and not (share > 0).any())
        if fallback:
            share = candidate.astype(float)
        return apportion(total, share, candidate, min_display=False), None, -1, fallback


class EqualArm(InitialAllocationArm):
    """An equal share for the candidate stores; no cap (spec §0/14)."""

    name = "equal"
    CAPPABLE = False

    def _share(self, view, o, candidate):
        return candidate.astype(float), None, -1


def _attributes(w, o: int) -> pd.DataFrame:
    """The option's public attributes + its initial buy (one row)."""
    return learning.option_attributes(w, np.array([o]))


class LookalikeArm(InitialAllocationArm):
    """The lookalike index share; the cap from the absolute forecast
    (`lookalike.LookalikeIndex.index`)."""

    name = "lookalike"
    CAPPABLE = True

    def __init__(self, base, cmap, settings: Settings | None = None, *, index):
        super().__init__(base, cmap, settings)
        self.index = index.freeze()

    def parameters(self) -> dict:
        return {**super().parameters(), "index": self.index.identity}

    def _share(self, view, o, candidate):
        index, level, absolute = self.index.index(_attributes(view.world, o).iloc[0], candidate)
        return index, self._coverage_cap(view, o, np.where(candidate, absolute, 0.0)), level


class ForecastArm(InitialAllocationArm):
    """The LightGBM early demand forecast share; the cap from the forecast
    (`forecast.Forecaster`)."""

    name = "forecast"
    CAPPABLE = True

    def __init__(self, base, cmap, settings: Settings | None = None, *, forecaster):
        super().__init__(base, cmap, settings)
        self.forecaster = forecaster.freeze()

    def parameters(self) -> dict:
        return {**super().parameters(), "forecaster": self.forecaster.identity}

    def _share(self, view, o, candidate):
        w = view.world
        forecast_ = np.zeros(len(candidate))
        m = np.flatnonzero(candidate)
        if m.size:
            rows = _attributes(w, o).iloc[np.zeros(m.size, dtype=np.int64)].reset_index(drop=True)
            rows["store"] = m
            X = forecast.features(rows, w.stores, self.forecaster.history_mix)
            forecast_[m] = self.forecaster.predict(X)
        return forecast_, self._coverage_cap(view, o, forecast_), -1


class OracleArm(InitialAllocationArm):
    """The measured early primary demand share; no cap (spec §3.3/5; Ruling R4)."""

    name = "oracle"
    CAPPABLE = False

    def __init__(self, base, cmap, settings: Settings | None = None, *,
                 early_demand: Mapping[tuple[str, str], float]):
        super().__init__(base, cmap, settings)
        demand: dict[str, dict[str, float]] = {}
        for (oid, sid), v in early_demand.items():
            v = float(v)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"early_demand[({oid!r}, {sid!r})] must be finite and non-negative: {v}")
            demand.setdefault(str(oid), {})[str(sid)] = v
        self.early_demand = MappingProxyType({o: MappingProxyType(d) for o, d in demand.items()})
        # the identity is a content digest: the sort only fixes the digest, no number depends on it
        self._identity = _digest(sorted([o, s, v] for o, d in demand.items() for s, v in d.items()))

    def parameters(self) -> dict:
        return {**super().parameters(), "early_demand": self._identity}

    def _share(self, view, o, candidate):
        w = view.world
        d = self.early_demand.get(str(w.options["option_id"].iloc[o]), {})
        stores = w.stores["store_id"].astype(str).to_numpy()
        return np.array([d.get(s, 0.0) for s in stores]), None, -1


class UncertaintyArm(InitialAllocationArm):
    """Share and cap from the base arm, the hold rate per option (`t_o[option_id]`, Task 7).

    `t_o` must cover every option the arm decides (`KeyError` otherwise); values in [0, 1).
    The effective settings are the base's (`t_o` instead of `Settings.hold`)."""

    name = "uncertainty"

    def __init__(self, base_arm: InitialAllocationArm, t_o: Mapping[str, float]):
        if isinstance(base_arm, UncertaintyArm):
            raise TypeError("the base of the uncertainty arm cannot be uncertainty")
        super().__init__(base_arm.base, base_arm.cmap, base_arm.settings)
        self.base_arm = base_arm
        self.CAPPABLE, self.MIN_DISPLAY = base_arm.CAPPABLE, base_arm.MIN_DISPLAY
        t = {}
        for oid, v in t_o.items():
            v = float(v)
            if not 0.0 <= v < 1.0:
                raise ValueError(f"t_o[{oid!r}] must be in [0, 1): {v}")
            t[str(oid)] = v
        self.t_o = MappingProxyType(t)

    def parameters(self) -> dict:
        # t_o overrides the base's `Settings.hold`: it is ignored in both places (two arms
        # that behave the same get the same key)
        settings = {**self.effective_settings(), "hold": None}
        base = self.base_arm.parameters()
        base = {**base, "settings": {**base["settings"], "hold": None}}
        return {"arm": self.name, "settings": settings,
                "base": {"class_name": type(self.base_arm).__qualname__, **base},
                "t_o": sorted([o, v] for o, v in self.t_o.items())}

    def _hold(self, view, o):
        oid = str(view.world.options["option_id"].iloc[o])
        if oid not in self.t_o:
            raise KeyError(f"uncertainty: no t_o for {oid}")
        return self.t_o[oid]

    def _decision(self, view, o, candidate, U, t, total):
        return self.base_arm._decision(view, o, candidate, U, t, total)


# ---------------------------------------------------------------------------
# ros replenishment
# ---------------------------------------------------------------------------


class RosReplenishment:
    """A target from the in-stock-day rate in the game season's `LINE` cells; `base`
    elsewhere (module note)."""

    def __init__(self, base, cmap, season: str = constants.GAME_SEASON):
        self.base = base
        self.cmap = cmap
        self.season = str(season)
        game_o = (cmap.option_season == self.season) & (cmap.option_line == constants.LINE)
        self._game_cell = game_o[cmap.cell_option]          # ONL included (those cells 0)

    def parameters(self) -> dict:
        return {"season": self.season, "history_days": constants.ROS_HISTORY_DAYS,
                "target_days": constants.ROS_TARGET_DAYS}

    def cells(self, view) -> np.ndarray:
        """[C] bool: the cells requested by rate today (game cell, physical, open, initial
        allocation done)."""
        h = self.cmap
        return (self._game_cell & ~h.cell_online & ~np.asarray(view.world.cell_outlet_transfer, dtype=bool)
                & np.asarray(view.store_open, dtype=bool)[h.cell_store]
                & (np.asarray(view.initial_allocation_day)[h.cell_option] < int(view.day)))

    def rate(self, view, c: np.ndarray) -> np.ndarray:
        """[len(c)] in-stock-day rate (units/day) from the last `ROS_HISTORY_DAYS` days; if the
        window has no in-stock day, since the option's initial allocation (Ruling R16); 0 if
        none at all."""
        d = int(view.day)
        start = max(d - constants.ROS_HISTORY_DAYS, 0)
        sales = np.asarray(view.sales_history[start:d][:, c], dtype=np.int64).sum(axis=0)
        in_stock = np.asarray(view.in_stock_history[start:d][:, c]).sum(axis=0)
        empty = np.flatnonzero(in_stock == 0)
        if empty.size:
            ce = c[empty]
            initial = np.asarray(view.initial_allocation_day)[self.cmap.cell_option[ce]]
            d0 = int(max(min(int(initial.min()), d), 0))
            # the days before the initial allocation arrives have no stock and no sales: a
            # common start is enough
            sales[empty] = np.asarray(view.sales_history[d0:d][:, ce], dtype=np.int64).sum(axis=0)
            in_stock[empty] = np.asarray(view.in_stock_history[d0:d][:, ce]).sum(axis=0)
        return np.divide(sales, in_stock, out=np.zeros(len(c)), where=in_stock > 0)

    def __call__(self, view) -> np.ndarray:
        request = np.array(self.base(view), dtype=np.int64, copy=True)
        request[self._game_cell] = 0
        c = np.flatnonzero(self.cells(view))
        if c.size:
            target = _ceil(self.rate(view, c) * constants.ROS_TARGET_DAYS)
            on_hand = np.asarray(view.store_stock, dtype=np.int64)[c] + np.asarray(view.in_transit, dtype=np.int64)[c]
            request[c] = np.maximum(target - on_hand, 0)
        return request


# ---------------------------------------------------------------------------
# Fixed schedule
# ---------------------------------------------------------------------------


class _Scheduled:
    def __init__(self, base, schedule, options):
        self.base = base
        self.schedule = schedule.freeze()
        self.options = np.unique(np.asarray(options, dtype=np.int64))
        self._set = frozenset(self.options.tolist())

    def parameters(self) -> dict:
        return {"schedule": self.schedule.identity, "options": self.options.tolist()}


class ScheduledRPT(_Scheduled):
    """The recorded RPT decision on `options`, `base(view)` on the others (module note)."""

    def __call__(self, view) -> dict:
        output = {o: v for o, v in dict(self.base(view)).items() if int(o) not in self._set}
        output.update({o: v for o, v in self.schedule.rpt_on(view.day).items() if int(o) in self._set})
        return output


class ScheduledMarkdown(_Scheduled):
    """The day's recorded markdown rate on `options`, `base(view)` on the others (module
    note)."""

    def __call__(self, view) -> np.ndarray:
        output = np.array(self.base(view), dtype=float, copy=True)
        output[self.options] = self.schedule.markdown_on(view.day)[self.options]
        return output
