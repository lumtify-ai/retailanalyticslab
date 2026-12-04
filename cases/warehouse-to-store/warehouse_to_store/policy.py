"""The arms (v4): the engine's `replenishment(View) -> [C]` callables and the post-run
check (spec §3.4, §4.1).

    arm = ARMS["rule"](lumoda("replenishment"), Settings(cap=2860))
    r = run(arm, name="rule", parameters={})          # the engine attaches the arm to the recorders
    compare_with_shipments(r)                         # must be empty

**Window.** Outside `Settings.window` (`[start, end]`, both ends included; the game
window by default) the arm returns the Lumoda rule it wraps (`base`) unchanged: before
the window the run is identical to the Lumoda run, after the window Lumoda takes over
again (no hand-over). The window's first Monday the arm prepares itself from the run's
own history and the shadow ledger splits the DC (`ShadowLedger.start`); every later
Monday the ledger reconciles the flows since the last Monday (`reconcile`, with the
recorders' live logs). Then every Monday:

    target [pairs] → split_to_sizes (shelf + in transit taken off) → request [C]
    → allocate(..., mask_c=engine_mask(view), on_hand_c=shelf + in transit) → dispatch [C]

An online pair's target and an online cell's request are 0 (R14; the engine mask leaves
them out too). The dispatch does not exceed the shadow ledger's stock and the ledger
equals the DC: dispatch per SKU ≤ `view.dc_stock` is checked every Monday, the engine's
proportional cut never steps in (`test_constrained_arm_engine_does_not_cut`).

**Attachment.** The engine (`run`) hands over the recorders (`initial_allocation`,
`outlet_transfer`) at the start of a run with `attach`; the arm resets its state there
(the same object starts afresh in a second run). An arm entering the window unattached
raises `RuntimeError` (the engine ran with `record=False`; the ledger cannot see the
gross flows).

**Arms** (`ARMS`; all `(base, settings=None, **extra)`):

    lumoda          Lumoda's cell request (`base(view)`: the shortfall to its own 28-day
                    target after shelf and in transit) is the request itself; no target
                    [pairs] is built, the log has NO `target_units` (Lumoda's request is in
                    `request_units`). Constrained, it always goes through `allocate` with
                    the `proportional` priority (instead of Settings.priority).
                    Unconstrained (`Settings.unconstrained`) it gives the request to the
                    engine unchanged: the engine's proportional cut splits it (the rule of
                    the equivalence run; no ledger is kept, the log is the masked request
                    and may differ from the shipments)
    rule            target = max(forecast, safety stock); the forecast `rule_forecast`
                    (last 7 days × week factor, censoring-corrected with sales ÷ in-stock
                    days), the safety stock `safety_stock` (the ros family with in-stock
                    days too)
    rule_simple     rule; the forecast is decision-time Simple's raw 7 days
                    (`snapshot.decision_time_forecast`, R18) × `pair_week_factor`.
                    `needs_history = True`; `multipliers` from the caller
    forecast        target = the LightGBM forecast (bare; `forecaster` from the caller)
    forecast_floor  target = max(LightGBM, safety stock)

The rule forecast of a pair that has never seen stock is 0, its target the safety stock
(R13; no fallback). The cover priority's denominator is the arm's forecast (not the
target; 0 in Lumoda, the proportional priority does not use it).

**Computed once** (the window's first Monday, from the run's own `View` history): the
special-day factors (`special_day_factors`) and the store size shares
(`store_size_shares`), from the first day of the published tables (`OFFLINE_START`,
2023-01-01; the same start as the offline learning) to the window start. They derive
from the run's inputs, so they do not enter the key separately. What is given from
outside (`Settings`, the forecaster's content identity, the multipliers' content
digest) enters `parameters()` (the engine key).

**Log** (`log_table() -> DataFrame`, the engine writes it to `logs["replenishment"]`):
long form, columns `day, date, item, cell, store_id, product_id, value`. The
`item == "request"` rows are the dispatch per cell (`value` units); the other items are
one row per Monday (`cell = -1`): `monday`, `target_units` (the target [pairs] total,
before shelf and in transit; not in the lumoda arm), `request_units` (the shortfall
split to sizes, before the mask), `off_mask_units`, `shipped_units`,
`unmet_request_units`, `loose_units`, `carton_count`, `carton_units`, `cap`, `cap_fill`,
`ledger_closed_units`, `ledger_loose_units` (after the dispatch) and the ledger's
reconciliation items `rec_*` (the `Reconciliation` fields). A DataFrame instead of the
plan's `list[dict]`: a FULL run's ~10⁶ request rows as dicts would need GBs of memory.
`request_table`, `week_table` read from the run (from the cache too);
`compare_with_shipments` compares the log with the run's `replenishment` shipment rows
(the difference rows; empty in a constrained arm).

**Opening pool check.** An initial allocation record decided on or before the window
start `d0` with its launch after `d0` would inflate the ledger's initial allocation
pool (the shipment may have left before `d0`; T4 note). It cannot happen at the start
of the game or the calibration in the published world; the arm still checks it in
`start` (`AssertionError`).

This module does not import `perakende_veri`, `warehouse_to_store.engine` or the
referee (`tests/test_leak.py`); it reads the `View` and the world's public fields.
"""

import copy
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from . import ordering, snapshot, source
from .allocation import PACK_RULES, PRIORITIES, UNCONSTRAINED, PackRule, Priority, allocate, engine_mask
from .constants import GAME_END, GAME_START, LOOSE_SHARE
from .forecast import OFFLINE_START, Forecaster, view_attributes, view_features
from .ledger import Reconciliation, ShadowLedger
from .need import (
    SafetyStock,
    pair_week_factor,
    rule_forecast,
    safety_stock,
    special_day_factors,
    split_to_sizes,
    store_size_shares,
)

LOG_COLUMNS = ("day", "date", "item", "cell", "store_id", "product_id", "value")
_REC_FIELDS = tuple(f.name for f in dataclasses.fields(Reconciliation) if f.name != "day")
# The week table's columns in the Turkish edition's order (its pivot sorts the items by
# their Turkish names; the English names sort differently). Nothing reads the columns by
# position; the order is kept so that the two editions' tables look the same.
WEEK_TABLE_ORDER = (
    "loose_units", "ledger_loose_units", "ledger_closed_units", "shipped_units", "target_units",
    "request_units", "unmet_request_units", "carton_units", "carton_count", "off_mask_units",
    "monday", "cap", "cap_fill", "rec_loose_units", "rec_unexplained_plus_units",
    "rec_unexplained_minus_units", "rec_opened_cartons", "rec_start",
    "rec_initial_allocation_loose_units", "rec_initial_allocation_pending_cartons",
    "rec_initial_allocation_dropped_cartons", "rec_initial_allocation_closed_units",
    "rec_initial_allocation_closed_cartons", "rec_initial_allocation_logged_cartons",
    "rec_closed_units", "rec_closed_cartons", "rec_own_shipped_units", "rec_previous_day",
    "rec_online_units", "rec_outlet_units", "rec_outlet_logged_units", "rec_delivered_loose_units",
    "rec_delivered_units", "rec_delivered_closed_cartons", "rec_delivery_count",
)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """The arm's constraint and window settings (all enter `parameters()`).

    pack           the pack rule: a `PACK_RULES` name (with its default parameters) or a
                   `PackRule` (the parameters the calibration chose)
    cap            the weekly loose picking cap, units (∞ = none); the calibration's
                   reference cap and its multiples from the caller
    priority       "cover" | "need" | "equal" | "proportional" (`allocate`)
    unconstrained  cap ∞ and no carton obligation (`UNCONSTRAINED`); ValueError if the
                   cap is finite
    safety_stock   the safety stock family and value (`rule`, `rule_simple`,
                   `forecast_floor`)
    window         the `[start, end]` in which the arm is active (both ends included);
                   Lumoda outside it

    The default pack ("A") and safety stock (statistical) are v2's choice; placeholders
    until Task 9's calibration, the game and the calibration give the values explicitly.
    """

    pack: str | PackRule = "A"
    cap: float = math.inf
    priority: Priority = "cover"
    unconstrained: bool = False
    safety_stock: SafetyStock = field(default_factory=lambda: SafetyStock("statistical"))
    window: tuple[date, date] = (GAME_START, GAME_END)

    def __post_init__(self):
        if not isinstance(self.pack, PackRule) and self.pack not in PACK_RULES:
            raise ValueError(f"the pack rule must be one of {sorted(PACK_RULES)} or a PackRule: {self.pack!r}")
        if self.priority not in PRIORITIES:
            raise ValueError(f"unknown priority: {self.priority!r}")
        t = float(self.cap)
        if math.isnan(t) or t < 0:
            raise ValueError(f"the cap must be ≥ 0: {self.cap}")
        if self.unconstrained and math.isfinite(t):
            raise ValueError("an unconstrained arm's cap must be ∞")
        if isinstance(self.pack, PackRule) and self.pack.name == "unconstrained" and not self.unconstrained:
            raise ValueError("pack=PackRule('unconstrained') only with unconstrained=True "
                             "(use Settings.unconstrained)")
        start, end = self.window
        if not start <= end:
            raise ValueError(f"the window starts after it ends: {self.window}")

    def pack_rule(self) -> PackRule:
        """The pack rule that goes to `allocate` (`UNCONSTRAINED` when unconstrained)."""
        if self.unconstrained:
            return UNCONSTRAINED
        return self.pack if isinstance(self.pack, PackRule) else PACK_RULES[self.pack]()

    def to_dict(self) -> dict:
        """The form that returns to canonical JSON (the engine key; ∞ as "inf")."""
        k = self.pack_rule()
        return {
            "pack": {"name": k.name, "alpha": k.alpha, "beta": k.beta, "gamma": k.gamma},
            "cap": "inf" if math.isinf(self.cap) else float(self.cap),
            "priority": self.priority,
            "unconstrained": bool(self.unconstrained),
            "safety_stock": {"family": self.safety_stock.family, "value": float(self.safety_stock.value)},
            "window": [self.window[0].isoformat(), self.window[1].isoformat()],
        }


def multiplier_digest(multipliers) -> str:
    """The content digest (SHA-256) of the multipliers
    (`retail_analytics.multipliers.Multipliers`): dict fields as sorted key → value,
    tables as CSV text."""
    h = hashlib.sha256()
    for f in dataclasses.fields(multipliers):
        v = getattr(multipliers, f.name)
        if isinstance(v, dict):
            text = json.dumps(sorted((repr(k), repr(x)) for k, x in v.items()))
        elif isinstance(v, pd.DataFrame):
            text = v.to_csv(index=False)
        else:
            text = repr(v)
        h.update(f.name.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
    return h.hexdigest()


def opening_pool_check(initial_allocation_log: list, launch_day: np.ndarray, d0: int) -> None:
    """`AssertionError` if there is a non-empty initial allocation record with
    `day <= d0 < max(launch, day)` (module note)."""
    for e in initial_allocation_log:
        day, o = int(e["day"]), int(e["args"][0])
        if day > d0:
            break
        if d0 < max(int(launch_day[o]), day) and np.asarray(e["output"]).sum() > 0:
            raise AssertionError(
                f"opening pool: option {o}'s initial allocation was decided on day {day}, its launch "
                f"{int(launch_day[o])} is after the window start ({d0}); the ledger pool may inflate")


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


class _Arm:
    """The common skeleton: window, attachment, ledger, allocation, log (module note).
    A subclass gives `_prepare_arm(view)` and `_request(view) -> (target_pair,
    forecast_pair, request_c)` (`target_pair` None: the arm builds no target, lumoda only)."""

    name = ""
    needs_history = False

    def __init__(self, base, settings: Settings | None = None):
        self.base = base
        self.settings = Settings() if settings is None else settings
        self._recorders: dict | None = None
        self._reset()

    # --- the engine interface -------------------------------------------------
    def attach(self, recorders: dict) -> None:
        missing = {"initial_allocation", "outlet_transfer"} - set(recorders)
        if missing:
            raise ValueError(f"recorder missing: {sorted(missing)}")
        self._recorders = dict(recorders)
        self._reset()

    def parameters(self) -> dict:
        return {"arm": self.name, "settings": self.settings.to_dict()}

    def log_table(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame({c: pd.Series(dtype=t) for c, t in zip(
                LOG_COLUMNS, ("int64", "datetime64[ns]", "object", "int64", "object", "object", "float64"))})
        return pd.concat(self._parts, ignore_index=True)

    def __call__(self, view) -> np.ndarray:
        d = pd.Timestamp(view.date).date()
        if not self.settings.window[0] <= d <= self.settings.window[1]:
            return self.base(view)
        return self._in_window(view)

    # --- inside the window ------------------------------------------------------
    def _reset(self) -> None:
        self._ledger: ShadowLedger | None = None
        self._last_day: int | None = None
        self._parts: list[pd.DataFrame] = []

    def _attached(self, view) -> None:
        if self._recorders is None:
            raise RuntimeError(f"{type(self).__name__} is in the window (day {view.day}) but attach(recorders) "
                               "was not called: run the engine with record=True")
        self._day_check(view)

    def _day_check(self, view) -> None:
        """If the day went back from the last window day it is a new run: an arm that keeps
        a ledger cannot enter a new run without `attach` (`RuntimeError`); an arm without a
        ledger (`_resets_itself`) resets its state and starts again."""
        d = int(view.day)
        if self._last_day is not None and d <= self._last_day:
            if not self._resets_itself():
                raise RuntimeError(f"day {d} before the last day ({self._last_day}): a new run starts with attach")
            self._reset()

    def _resets_itself(self) -> bool:
        return False

    def _prepare(self, view) -> None:
        """The window's first Monday: indexes from the world and the arm's one-off computations."""
        w = view.world
        d = int(view.day)
        if pd.Timestamp(w.calendar["date"].iloc[d]).normalize() != pd.Timestamp(view.date).normalize():
            raise ValueError("the world's calendar is not aligned with the View's day")
        self._w = w
        self._cell_map = source.build_cell_map(w)
        self._cell_store_id = w.stores["store_id"].to_numpy().astype(str)[self._cell_map.cell_store]
        self._cell_product_id = w.products["product_id"].to_numpy().astype(str)[self._cell_map.cell_sku]
        self._prepare_arm(view)

    def _prepare_arm(self, view) -> None:
        pass

    def _published_history(self, view) -> tuple[np.ndarray, pd.DataFrame, int]:
        """(sales [OFFLINE_START, today), the calendar starting from the same rows, row count)."""
        d = int(view.day)
        day0 = pd.Timestamp(view.date).normalize() - pd.Timedelta(days=d)
        i0 = int((pd.Timestamp(OFFLINE_START) - day0).days)
        if not 0 <= i0 < d:
            raise ValueError(f"the window start ({pd.Timestamp(view.date).date()}) must be after the "
                             f"published history ({OFFLINE_START})")
        calendar = self._w.calendar.iloc[i0:].reset_index(drop=True)
        return np.asarray(view.sales_history)[i0:d], calendar, d - i0

    def _allocation_rule(self) -> tuple[PackRule, float, str]:
        s = self.settings
        return s.pack_rule(), (math.inf if s.unconstrained else float(s.cap)), s.priority

    def _in_window(self, view) -> np.ndarray:
        self._attached(view)
        d = int(view.day)
        if self._ledger is None:
            self._prepare(view)
            self._ledger = ShadowLedger(self._w, LOOSE_SHARE)
            opening_pool_check(self._recorders["initial_allocation"].log,
                               self._w.options["launch_day"].to_numpy(), d)
            rec = self._ledger.start(view)
        else:
            rec = self._ledger.reconcile(view, self._recorders["initial_allocation"].log,
                                         self._recorders["outlet_transfer"].log)
        h = self._cell_map
        target_pair, forecast_pair, request = self._request(view)
        request = np.where(h.cell_online, 0, np.maximum(np.asarray(request, dtype=np.int64), 0))
        mask = engine_mask(view)
        rule, cap, priority = self._allocation_rule()
        stock, in_transit = np.asarray(view.store_stock), np.asarray(view.in_transit)
        dispatch = allocate(request, self._ledger, self._w, rule=rule, cap=cap, priority=priority,
                            forecast_pair=forecast_pair, on_hand_c=stock + in_transit, mask_c=mask)
        shipped = dispatch.cell_units
        dc = np.asarray(view.dc_stock)
        if (np.bincount(h.cell_sku, shipped, minlength=len(dc)) > dc).any() or shipped[~mask].any():
            raise RuntimeError(f"day {d}: the dispatch exceeds the DC or the engine mask (ledger record)")
        target = {} if target_pair is None else {"target_units": float(np.sum(target_pair))}
        self._log(view, shipped, {
            **target,
            "request_units": int(request.sum()),
            "off_mask_units": int(request[~mask].sum()),
            "shipped_units": int(shipped.sum()),
            "unmet_request_units": int(request[mask].sum() - shipped.sum()),
            "loose_units": dispatch.loose_units,
            "carton_count": dispatch.carton_count,
            "carton_units": dispatch.carton_units,
            "cap": cap,
            "cap_fill": dispatch.cap_fill,
            "ledger_closed_units": int(self._ledger.closed_units().sum()),
            "ledger_loose_units": int(self._ledger.loose.sum()),
            **{f"rec_{a}": float(getattr(rec, a)) for a in _REC_FIELDS},
        })
        self._last_day = d
        return shipped

    def _log(self, view, shipped: np.ndarray, summary: dict) -> None:
        d = int(view.day)
        day_date = pd.Timestamp(view.date).normalize()
        c = np.flatnonzero(shipped)
        items = {"monday": 1.0, **summary}
        n = len(items)
        self._parts.append(pd.DataFrame({
            "day": np.full(len(c) + n, d, dtype=np.int64),
            "date": np.full(len(c) + n, day_date.to_datetime64(), dtype="datetime64[ns]"),
            "item": np.array(["request"] * len(c) + list(items), dtype=object),
            "cell": np.concatenate([c, np.full(n, -1)]).astype(np.int64),
            "store_id": np.concatenate([self._cell_store_id[c], np.full(n, "")]).astype(object),
            "product_id": np.concatenate([self._cell_product_id[c], np.full(n, "")]).astype(object),
            "value": np.concatenate([shipped[c].astype(float),
                                     np.array([float(v) for v in items.values()])]),
        }))

    def _request(self, view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError


class LumodaArm(_Arm):
    """Lumoda's cell request is the target; constrained it goes through `allocate` with
    the proportional priority, unconstrained to the engine unchanged (module note)."""

    name = "lumoda"

    def __init__(self, base, settings: Settings | None = None):
        super().__init__(base, dataclasses.replace(Settings() if settings is None else settings,
                                                   priority="proportional"))

    def _in_window(self, view) -> np.ndarray:
        if not self.settings.unconstrained:
            return super()._in_window(view)
        self._day_check(view)
        request = np.asarray(self.base(view))
        if self._last_day is None:
            self._prepare(view)
        mask = engine_mask(view)
        self._log(view, np.where(mask, np.maximum(request, 0), 0),
                  {"request_units": int(np.maximum(request, 0).sum()),
                   "off_mask_units": int(np.maximum(request, 0)[~mask].sum())})
        self._last_day = int(view.day)
        return request

    def _resets_itself(self) -> bool:
        return self.settings.unconstrained     # unconstrained Lumoda keeps no ledger, needs no attachment

    def _request(self, view):
        # no target (None): Lumoda's request is already the shortfall after shelf and in transit
        return None, np.zeros(len(self._cell_map.pair_store)), np.asarray(self.base(view), dtype=np.int64)


class _TargetArm(_Arm):
    """The arms that build a target [pairs]: size shares once, target → `split_to_sizes`."""

    def _prepare_arm(self, view) -> None:
        sales, _, n = self._published_history(view)
        self._shares = store_size_shares(sales, self._cell_map, n)

    def _request(self, view):
        target, forecast = self._target(view)
        h = self._cell_map
        target = np.where(h.pair_online, 0.0, target)
        forecast = np.where(h.pair_online, 0.0, forecast)
        request = split_to_sizes(target, self._shares, np.asarray(view.store_stock), np.asarray(view.in_transit), h)
        return target, forecast, request

    def _safety_stock(self, view) -> np.ndarray:
        return safety_stock(np.asarray(view.sales_history), self._cell_map, int(view.day),
                            self.settings.safety_stock, np.asarray(view.in_stock_history))

    def _target(self, view) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class RuleArm(_TargetArm):
    """target = max(rule forecast, safety stock); the special-day factors once."""

    name = "rule"

    def _prepare_arm(self, view) -> None:
        super()._prepare_arm(view)
        sales, calendar, n = self._published_history(view)
        self._factors = special_day_factors(sales, self._cell_map, calendar, n)

    def _forecast(self, view) -> np.ndarray:
        return rule_forecast(np.asarray(view.sales_history), self._cell_map, int(view.day), self._factors,
                             np.asarray(view.in_stock_history), calendar=self._w.calendar)

    def _target(self, view):
        forecast = self._forecast(view)
        return np.maximum(forecast, self._safety_stock(view)), forecast


class RuleSimpleArm(RuleArm):
    """Rule; the forecast is decision-time Simple × the week factor (needs the history record)."""

    name = "rule_simple"
    needs_history = True

    def __init__(self, base, settings: Settings | None = None, *, multipliers):
        super().__init__(base, settings)
        self.multipliers = copy.deepcopy(multipliers)      # even if the caller's object changes later
        self._multiplier_digest = multiplier_digest(self.multipliers)

    def parameters(self) -> dict:
        return {**super().parameters(), "multipliers": self._multiplier_digest}

    def _prepare_arm(self, view) -> None:
        super()._prepare_arm(view)
        self._builder = snapshot.DailyBuilder(self._w)

    def _forecast(self, view) -> np.ndarray:
        raw = snapshot.decision_time_forecast(view, self.multipliers, self._cell_map, builder=self._builder)
        return raw * pair_week_factor(self._cell_map, self._w.calendar, int(view.day), self._factors)


class ForecastArm(_TargetArm):
    """target = the LightGBM forecast (no floor)."""

    name = "forecast"

    def __init__(self, base, settings: Settings | None = None, *, forecaster: Forecaster):
        super().__init__(base, settings)
        self.forecaster = forecaster.freeze()

    def parameters(self) -> dict:
        return {**super().parameters(), "forecaster": self.forecaster.identity}

    def _prepare_arm(self, view) -> None:
        super()._prepare_arm(view)
        self._attributes = view_attributes(self._w, self._cell_map)

    def _forecast(self, view) -> np.ndarray:
        return self.forecaster.predict(view_features(view, self._cell_map, self._attributes))

    def _target(self, view):
        forecast = self._forecast(view)
        return forecast, forecast


class ForecastFloorArm(ForecastArm):
    """target = max(LightGBM, safety stock): the same floor as the rule, another forecast."""

    name = "forecast_floor"

    def _target(self, view):
        forecast = self._forecast(view)
        return np.maximum(forecast, self._safety_stock(view)), forecast


ARMS = {"lumoda": LumodaArm, "rule": RuleArm, "rule_simple": RuleSimpleArm, "forecast": ForecastArm,
        "forecast_floor": ForecastFloorArm}


# ---------------------------------------------------------------------------
# Post-run check
# ---------------------------------------------------------------------------


def _log_of(run_) -> pd.DataFrame:
    k = run_.logs.get("replenishment")
    if k is None:
        raise ValueError("the run has no replenishment log (the arm gives no log table)")
    if k.empty and "item" not in k.columns:
        return pd.DataFrame(columns=list(LOG_COLUMNS))
    return k


def request_table(run_) -> pd.DataFrame:
    """The arm's dispatch per cell: `day, date, cell, store_id, product_id, units` (int64).

    The rows come from the array the arm gave the engine (AFTER `allocate`: pack, cap,
    stock and mask applied, i.e. the shipment), not the request before the cut; that is
    the weekly total `request_units` of `week_table`."""
    k = _log_of(run_)
    k = k[k["item"] == "request"]
    return pd.DataFrame({
        "day": k["day"].to_numpy(dtype=np.int64),
        "date": pd.to_datetime(k["date"]).to_numpy("datetime64[ns]"),
        "cell": k["cell"].to_numpy(dtype=np.int64),
        "store_id": k["store_id"].astype(str).to_numpy(),
        "product_id": k["product_id"].astype(str).to_numpy(),
        "units": np.rint(k["value"].to_numpy(dtype=float)).astype(np.int64),
    })


def week_table(run_) -> pd.DataFrame:
    """The summary items per Monday (wide form; a row = an arm's window Monday; the
    columns are the items of the module note, in the Turkish edition's order
    (`WEEK_TABLE_ORDER`)). `target_units` is the target [pairs] total (before shelf and in
    transit); the lumoda arm builds no target, so this column is not there, Lumoda's
    request is `request_units`."""
    k = _log_of(run_)
    k = k[k["item"] != "request"]
    if k.empty:
        return pd.DataFrame(columns=["day", "date"])
    t = k.pivot_table(index=["day", "date"], columns="item", values="value", aggfunc="first", sort=True)
    t.columns.name = None
    known = [c for c in WEEK_TABLE_ORDER if c in t.columns]
    t = t[known + sorted(c for c in t.columns if c not in WEEK_TABLE_ORDER)]
    return t.reset_index()


def compare_with_shipments(run_) -> pd.DataFrame:
    """The difference rows between the request the arm logged on its window Mondays and
    the run's `shipment` rows of type `replenishment` (departure day, destination store,
    product): `date, store_id, product_id, request, shipped`. If the log has no window
    Monday `ValueError` (an empty result must not mean "nothing was checked"). Must be
    empty in a constrained arm: if not, the engine cut or zeroed the request, the shadow
    ledger drifted. The rows in canonical (date, store, product) order (the Turkish
    edition's text order)."""
    k = _log_of(run_)
    days = pd.to_datetime(k.loc[k["item"] == "monday", "date"]).unique()
    if len(days) == 0:
        raise ValueError("no window Monday in the log: nothing to compare "
                         "(the arm never entered the window or the log is empty)")
    key = ["date", "store_id", "product_id"]
    req = request_table(run_).groupby(key, as_index=False)["units"].sum().rename(columns={"units": "request"})
    sv = run_.table("shipment", ["date", "destination", "product_id", "units", "type"])
    sv = sv[(sv["type"].astype(str) == "replenishment").to_numpy()]
    sv = pd.DataFrame({"date": pd.to_datetime(sv["date"]).dt.normalize().to_numpy("datetime64[ns]"),
                       "store_id": sv["destination"].astype(str).to_numpy(),
                       "product_id": sv["product_id"].astype(str).to_numpy(),
                       "shipped": sv["units"].to_numpy(dtype=np.int64)})
    sv = sv[sv["date"].isin(days)].groupby(key, as_index=False)["shipped"].sum()
    m = req.merge(sv, on=key, how="outer")
    m[["request", "shipped"]] = m[["request", "shipped"]].fillna(0).astype(np.int64)
    m = m[m["request"] != m["shipped"]]
    return ordering.sort_frame(m, ["date", ("store_id", "store_id"), ("product_id", "product_id")]).reset_index(drop=True)
