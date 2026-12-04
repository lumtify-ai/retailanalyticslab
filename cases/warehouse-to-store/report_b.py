"""The data half of the report: the input of every number `report.py` prints comes from here
(from the cache).

This file **does not run the engine**. It opens the game runs from `output/runs/` with the
key in `output/game.json`, for reading only (`Cache`): if the meta is missing, the key
differs from game.json's, or the record was not written with today's run code, v4 file and
library versions, `RuntimeError` (the report prints nothing to stdout; first the grid:
`python -m warehouse_to_store.game grid`). Unlike `engine.run`, the reader does not delete
a broken record and does not run a missing run.

Inputs:

    output/game.json, paths.json, calibration.json, story.json, equality.json   (measured records)
    output/runs/<name>_<key>/                  (the runs' tables, hidden truth, arm logs)
    data/output/en/lumoda-v4.duckdb            (the published world: DATA, the story's DC stock)
    output/forecast/path0.json                 (the path 0 LightGBM; its identity must be the runs')

**Rebuilding the rule's target** (`rebuild_target`). The arm's log keeps only the target
total per Monday (`target_units`); how many pairs the floor binds, the gap between sum and
max and the effect of the censoring correction on the target need the target at pair level.
The report builds the history the arm saw each Monday from the run's own tables: the sales
matrix from the positive rows of `sales` (the raw run table: no dirty records), the
in-stock matrix from the flows (`in_stock_matrix`: starting from a Monday snapshot, each
day the arrivals are added before the sales and the shipments leaving the store taken off;
sales and returns at the end of the day; the engine's step-14 `stock > 0` flag), the
special-day factors from the history up to the window start (`need.special_day_factors`,
the same input as the arm's one-off computation). Then `need.rule_forecast` and
`safety_stock` are called with the arm's own functions. Conservation: the rebuilt physical
target total equals the arm's logged `target_units` every Monday (`TARGET_TOLERANCE`). The
shared `stock.daily_store` is not used: the days it does not count as "eligible" (a new
store's opening week, before launch) differ from the engine's flag.

**LightGBM's first Monday** (`first_monday_lgbm`): on the game's first Monday every arm's
history is the same (before the window all are Lumoda). The features are built from the
same matrices with `forecast.feature_table`, the forecast with the path 0 model;
conservation: the physical total equals `forecast_ref`'s first-Monday `target_units`.

**Diagnosis** (Ruling R33, `diagnosis`): from the arms' hidden truth in the window, in
physical stores, the demand cell-days and the unmet demand are grouped in three slices:
the launch group (the AW25 options launched in the window, waves 2–3, by days since launch;
earlier ones), line × window half, line × size class (core size order 2–4, edge, one size).
Conservation: the groups' totals equal the arm's metric (`demand_units`, `availability`).

**Canonical order.** The Turkish edition sorts the diagnosis groups and slices by their
Turkish labels as text; the English labels sort differently ("second half" sorts before
"first half" in Turkish, "edge" < "one size" < "core", the AW25 wave-1 group first and the
earlier seasons last, the slices week < launch < line × size < line × half). The printed
row order and the order of the float sums of the contributions follow the Turkish one
through `group_key` and `SLICE_ORDER`. Ids go through `ordering` (the story's shipments by
destination). Line labels are the same in both editions (Basic, Collection, NOS, Outlet), so
grouping by line needs no key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import order
from retail_analytics import source as shared_source

from warehouse_to_store import constants, engine, forecast, game, need, ordering, policy, source
from warehouse_to_store import paths as paths_module
from warehouse_to_store.source import ONLINE, _CellIndex

OUTPUT = constants.OUTPUT
GAME_START, GAME_END = constants.GAME_START, constants.GAME_END
VERSION_PACKAGES = ("numpy", "pandas", "pyarrow", "lightgbm", "scikit-learn")
KEY_FIELDS = ("name", "parameters", "initial_buy_ratio", "record", "types", "policies", "demand_seed",
              "operations_seed", "scale", "n_days", "code", "data", "versions")
TARGET_TOLERANCE = 1e-9         # rebuilt target / log − 1, every Monday (exact)
HISTORY_DAYS = 56               # LightGBM's longest window (8 weeks) and the statistical family
IN_STOCK_DAYS = 28              # the ros family's window; the in-stock matrix is built this far back
CORE = (2, 3, 4)                # the same as metrics.CORE_SIZES (the broken-pair definition)
DC = "DC"

# The diagnosis and frontier arms (R33): constrained Lumoda, the rule reference + the horizon
# sweep; the others context
FRONTIER_ARMS = ("lumoda_ref", "rule_ref", "rule_horizon_14", "rule_horizon_21", "rule_horizon_28")
DIAGNOSIS_ARMS = ("lumoda_unconstrained",) + FRONTIER_ARMS + ("forecast_floor_ref", "forecast_ref",
                                                             "rule_simple_ref")
# The runs whose rule target is rebuilt (the family sweep + the widest horizon)
TARGET_RUNS = ("rule_ref", "rule_ss_ros", "rule_ss_statistical", "rule_horizon_28")
# Buy level → the rule run nearest the reference point (DC: initial buy, ledger start)
BUY_RUNS = {0.4: "rule_a040_priority_cover", 0.7: "demo_rule_a070_loose", 1.0: "rule_ref"}


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def _json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: first the grid, paths and story steps (README)")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Reading from the cache (does not run)
# ---------------------------------------------------------------------------


def current_identity() -> dict:
    """Today's run code digest, the v4 file's fingerprint, the library versions."""
    return {"code": engine.code_digest(), "data": engine.data_fingerprint(),
            "versions": {p: engine._version(p) for p in VERSION_PACKAGES}}


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def record_problems(meta: dict, expected_key: str, current: dict) -> list[str]:
    """The inconsistencies of a cached run record with today's code, data and game.json
    (empty: valid): the key equals game.json's; `code`, `data`, `versions` current; the digest
    of the meta's key fields is the key itself (`engine.run` looks it up with the same
    digest)."""
    problems = []
    if meta.get("key") != expected_key:
        problems.append("the key differs from the measured record in game.json")
    for a in ("code", "data", "versions"):
        if not _same(meta.get(a), current.get(a)):
            problems.append(f"{a} differs from today's")
    content = {a: meta[a] for a in KEY_FIELDS if a in meta}
    if engine._digest(content) != meta.get("key"):
        problems.append("the digest of the meta fields does not give the key")
    return problems


class Cache:
    """Opens game.json's runs from the cache (runs nothing, deletes nothing); counts the
    opened ones in `opened`."""

    def __init__(self, runs: dict, folder: Path = engine.RUN_DIR, current: dict | None = None):
        self.runs = runs
        self.folder = Path(folder)
        self.current = current if current is not None else current_identity()
        self.opened: set[str] = set()

    def open(self, name: str, *, logs: bool = True) -> engine.RunRecord:
        e = self.runs.get(name)
        if e is None:
            raise RuntimeError(f"{name} is not in game.json: first `python -m warehouse_to_store.game grid`")
        d = engine._folder(self.folder, name, e["key"])
        meta_path = d / "meta.json"
        if not meta_path.exists():
            raise RuntimeError(f"{name}: the run is not in the cache ({d}); the report does not run the engine, "
                               "first the grid")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        problems = record_problems(meta, e["key"], self.current)
        if problems:
            raise RuntimeError(f"{name}: the cache record is invalid ({'; '.join(problems)}); measure the grid again")
        files = ([d / f"table_{a}.parquet" for a in meta["tables"]]
                 + [d / f"log_{a}.parquet" for a in meta["logs"]] + [d / "truth.parquet"])
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise RuntimeError(f"{name}: files missing from the cache record: {missing}")
        logs_ = ({a: pd.read_parquet(d / f"log_{a}.parquet") for a in meta["logs"]} if logs else {})
        self.opened.add(name)
        return engine.RunRecord(folder=d, meta=meta, logs=logs_, from_cache=True)


def _read(run_, name: str, columns, start=None, end=None, column: str = "date", extra=None) -> pd.DataFrame:
    """The run's Parquet table (or "truth"), only `columns`, `column` ∈ [start, end]."""
    filters = list(extra or [])
    if start is not None:
        filters.append((column, ">=", _ts(start)))
    if end is not None:
        filters.append((column, "<", _ts(end) + pd.Timedelta(days=1)))
    return pd.read_parquet(run_._path(name), columns=list(columns), filters=filters or None)


# ---------------------------------------------------------------------------
# The world: the cell axis and the pairs on sale
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Axis:
    w: object
    h: source.CellMap
    idx: _CellIndex
    day0: pd.Timestamp

    @property
    def C(self) -> int:
        return len(self.h.cell_sku)

    @property
    def OC(self) -> int:
        return len(self.h.pair_store)

    def world_day(self, date_) -> int:
        return int((_ts(date_) - self.day0).days)

    def pairs_on_sale(self, date_) -> np.ndarray:
        """bool[OC]: physical, the option on sale (launch ≤ day < exit), the store open."""
        d = self.world_day(date_)
        o = self.h.pair_option
        launch = self.w.options["launch_day"].to_numpy()[o]
        exit_ = self.w.options["exit_day"].to_numpy()[o]
        t = _ts(date_).to_datetime64()
        op = pd.to_datetime(self.w.stores["opening_date"]).to_numpy()
        cl = pd.to_datetime(self.w.stores["closing_date"]).to_numpy()
        is_open = (np.isnat(op) | (op <= t)) & (np.isnat(cl) | (cl > t))
        return (~self.h.pair_online) & (launch <= d) & (d < exit_) & is_open[self.h.pair_store]


def build_axis() -> Axis:
    w = engine.world("full", 1.0)
    return Axis(w=w, h=source.build_cell_map(w), idx=_CellIndex(source.cell_key(w)),
                day0=_ts(w.calendar["date"].iloc[0]))


def mondays(start: date = GAME_START, end: date = GAME_END) -> list[pd.Timestamp]:
    return list(pd.date_range(_ts(start), _ts(end), freq="W-MON"))


# ---------------------------------------------------------------------------
# Matrices (from the run's own tables)
# ---------------------------------------------------------------------------


def sales_matrix(run_, E: Axis, start, end, dtype=np.int32) -> np.ndarray:
    """`[day, C]` gross sales (positive rows), day 0 = `start`."""
    s = _read(run_, "sales", ["date", "store_id", "product_id", "units"], start, end, extra=[("units", ">", 0)])
    h = E.idx.categorical(s["store_id"].array, s["product_id"].array)
    d = ((s["date"] - _ts(start)).dt.days).to_numpy()
    n = int((_ts(end) - _ts(start)).days) + 1
    M = np.zeros((n, E.C), dtype=dtype)
    v = h >= 0
    np.add.at(M, (d[v], h[v]), s["units"].to_numpy()[v].astype(dtype))
    return M


def _daily(df, h, d, value, n: int, C: int, mask=None) -> np.ndarray:
    M = np.zeros((n, C), dtype=np.int32)
    v = (h >= 0) & (d >= 0) & (d < n)
    if mask is not None:
        v &= mask
    np.add.at(M, (d[v], h[v]), value[v])
    return M


def in_stock_matrix(run_, E: Axis, mat_start, start, end) -> np.ndarray:
    """bool `[day, C]` (day 0 = `mat_start`): the physical cell's stock before sales > 0, on
    the days `[start, end]` (`start` a Monday). The start is `start` morning's snapshot (the
    previous day's close); each day stock before sales = yesterday's close + arrivals −
    shipments leaving the store, close = before sales − sales + returns (the engine's order
    of the day: transfers, sales, returns)."""
    start, end, mat_start = _ts(start), _ts(end), _ts(mat_start)
    if start.weekday() != 0:
        raise ValueError(f"the in-stock matrix starts from a Monday snapshot: {start.date()}")
    n_b = int((end - start).days) + 1
    C = E.C
    st = _read(run_, "stock", ["date", "store_id", "product_id", "units"], start, start)
    h = E.idx.categorical(st["store_id"].array, st["product_id"].array)
    stock = np.zeros(C, dtype=np.int64)
    np.add.at(stock, h[h >= 0], st["units"].to_numpy()[h >= 0])
    sv = _read(run_, "shipment", ["arrival_date", "destination", "product_id", "units"], start, end,
               column="arrival_date")
    inflow = _daily(sv, E.idx.categorical(sv["destination"].array, sv["product_id"].array),
                    ((sv["arrival_date"] - start).dt.days).to_numpy(), sv["units"].to_numpy(), n_b, C)
    sv = _read(run_, "shipment", ["date", "source", "product_id", "units"], start, end)
    outflow = _daily(sv, E.idx.categorical(sv["source"].array, sv["product_id"].array),
                     ((sv["date"] - start).dt.days).to_numpy(), sv["units"].to_numpy(), n_b, C)
    del sv
    sa = _read(run_, "sales", ["date", "store_id", "product_id", "units"], start, end)
    hs = E.idx.categorical(sa["store_id"].array, sa["product_id"].array)
    ds = ((sa["date"] - start).dt.days).to_numpy()
    a = sa["units"].to_numpy()
    sold = _daily(sa, hs, ds, a, n_b, C, a > 0)
    returned = _daily(sa, hs, ds, -a, n_b, C, a < 0)
    del sa
    M = np.zeros((int((end - mat_start).days) + 1, C), dtype=bool)
    off = int((start - mat_start).days)
    phys = ~E.h.cell_online
    for d in range(n_b):
        before = stock + inflow[d] - outflow[d]
        M[off + d] = (before > 0) & phys
        stock = before - sold[d] + returned[d]
    return M


def _calendar(E: Axis, mat_start) -> pd.DataFrame:
    return E.w.calendar.iloc[E.world_day(mat_start):].reset_index(drop=True)


def special_day_factors(run_, E: Axis) -> dict[str, float]:
    """The arm's one-off computation: the run's history from `OFFLINE_START` to the window
    start."""
    start = _ts(forecast.OFFLINE_START)
    last = _ts(GAME_START) - pd.Timedelta(days=1)
    S = sales_matrix(run_, E, start, last, dtype=np.int16)
    n = S.shape[0]
    return need.special_day_factors(S, E.h, _calendar(E, start), n)


# ---------------------------------------------------------------------------
# The rule's target
# ---------------------------------------------------------------------------


def _target_week_demand(run_, E: Axis, mon: list[pd.Timestamp]) -> np.ndarray:
    """Per Monday the physical true demand of the target week [mon+1, mon+7]."""
    g = _read(run_, "truth", ["date", "store_id", "demand"], mon[0] + pd.Timedelta(days=1),
              mon[-1] + pd.Timedelta(days=7))
    g = g[(g["store_id"].astype(str) != ONLINE).to_numpy()]
    daily = g.groupby(g["date"].dt.normalize())["demand"].sum()
    return np.array([float(daily[(daily.index > p) & (daily.index <= p + pd.Timedelta(days=7))].sum())
                     for p in mon])


@dataclass
class TargetResult:
    name: str
    safety_stock: dict
    monday: list                       # Timestamp
    logged_target: np.ndarray          # the arm's log (every physical pair)
    new_target: np.ndarray             # rebuilt (every physical pair)
    on_sale: np.ndarray                # the number of pairs on sale
    forecast: np.ndarray               # Σ forecast (on sale)
    forecast_raw: np.ndarray           # Σ forecast without the censoring correction (divided by calendar days)
    ss_total: np.ndarray               # Σ safety stock (on sale)
    target: np.ndarray                 # Σ max(forecast, ss) (on sale)
    target_raw: np.ndarray             # Σ max(forecast_raw, ss)
    total: np.ndarray                  # Σ (forecast + ss)
    binding: np.ndarray                # pairs on sale where ss > forecast
    binding_zero: np.ndarray           # of these, those with a forecast of 0
    demand: np.ndarray                 # the target week's true demand (physical)


def rebuild_target(run_, E: Axis, factors: dict, ss: need.SafetyStock) -> TargetResult:
    """Module note. The Mondays from the arm's log (`policy.week_table`)."""
    week = policy.week_table(run_)
    mon = [_ts(t) for t in week["date"]]
    mat_start = _ts(GAME_START) - pd.Timedelta(days=HISTORY_DAYS)
    S = sales_matrix(run_, E, mat_start, GAME_END)
    ST = in_stock_matrix(run_, E, mat_start, _ts(GAME_START) - pd.Timedelta(days=IN_STOCK_DAYS), GAME_END)
    calendar = _calendar(E, mat_start)
    phys = ~E.h.pair_online
    field_ = {a: [] for a in ("new_target", "on_sale", "forecast", "forecast_raw", "ss_total", "target", "target_raw",
                              "total", "binding", "binding_zero")}
    for p in mon:
        d = int((p - mat_start).days)
        fc = need.rule_forecast(S, E.h, d, factors, ST, calendar=calendar)
        raw = need.rule_forecast(S, E.h, d, factors, None, calendar=calendar)
        g = need.safety_stock(S, E.h, d, ss, ST)
        tgt = np.maximum(fc, g)
        sale = E.pairs_on_sale(p)
        field_["new_target"].append(float(np.where(phys, tgt, 0.0).sum()))
        field_["on_sale"].append(int(sale.sum()))
        field_["forecast"].append(float(fc[sale].sum()))
        field_["forecast_raw"].append(float(raw[sale].sum()))
        field_["ss_total"].append(float(g[sale].sum()))
        field_["target"].append(float(tgt[sale].sum()))
        field_["target_raw"].append(float(np.maximum(raw, g)[sale].sum()))
        field_["total"].append(float((fc + g)[sale].sum()))
        b = sale & (g > fc)
        field_["binding"].append(int(b.sum()))
        field_["binding_zero"].append(int((b & (fc <= 0)).sum()))
    del S, ST
    return TargetResult(name=run_.meta["name"], safety_stock={"family": ss.family, "value": ss.value}, monday=mon,
                        logged_target=week["target_units"].to_numpy(dtype=float),
                        demand=_target_week_demand(run_, E, mon),
                        **{a: np.array(v) for a, v in field_.items()})


@dataclass
class FirstMonday:
    date: pd.Timestamp
    on_sale: int
    rule_forecast: float               # the pairs on sale
    lgbm_forecast: float
    rule_target: float                 # max(rule forecast, ss)
    floor_target: float                # max(LightGBM, ss)
    demand: float                      # the target week's true demand (physical)
    lgbm_physical: float               # every physical pair (conservation: the forecast_ref log)
    floor_physical: float              # max(LightGBM, ss), every physical pair (the forecast_floor_ref log)
    logged_forecast: float
    logged_floor: float
    forecaster: str


def first_monday_lgbm(run_, E: Axis, factors: dict, ss: need.SafetyStock, forecaster_path: Path,
                      logged_forecast: float, logged_floor: float) -> FirstMonday:
    """Module note. `run_` any window arm (up to the first Monday every run is the same)."""
    p = _ts(GAME_START)
    mat_start = p - pd.Timedelta(days=HISTORY_DAYS)
    last = p - pd.Timedelta(days=1)
    S = sales_matrix(run_, E, mat_start, last)
    ST = in_stock_matrix(run_, E, mat_start, p - pd.Timedelta(days=IN_STOCK_DAYS), last)
    d = HISTORY_DAYS
    t = forecast.Forecaster.load(forecaster_path).freeze()
    at = forecast.build_attributes(E.w, E.h, mat_start)
    lgbm = t.predict(forecast.feature_table(S, ST, E.h, at, d))
    calendar = _calendar(E, mat_start)
    fc = need.rule_forecast(S, E.h, d, factors, ST, calendar=calendar)
    g = need.safety_stock(S, E.h, d, ss, ST)
    sale = E.pairs_on_sale(p)
    phys = ~E.h.pair_online
    return FirstMonday(
        date=p, on_sale=int(sale.sum()), rule_forecast=float(fc[sale].sum()), lgbm_forecast=float(lgbm[sale].sum()),
        rule_target=float(np.maximum(fc, g)[sale].sum()), floor_target=float(np.maximum(lgbm, g)[sale].sum()),
        demand=float(_target_week_demand(run_, E, [p])[0]), lgbm_physical=float(lgbm[phys].sum()),
        floor_physical=float(np.maximum(lgbm, g)[phys].sum()), logged_forecast=logged_forecast,
        logged_floor=logged_floor, forecaster=t.identity)


# ---------------------------------------------------------------------------
# Diagnosis (R33)
# ---------------------------------------------------------------------------


AGE_GROUPS = ("0–13 days since launch", "14–27 days since launch", "28+ days since launch")
LAUNCHED = "launched in the window, "
WAVE_1 = "AW25 wave 1"
EARLIER = "earlier seasons"
HALVES = {"first": "first half of the window (weeks 1–9)", "second": "second half of the window (weeks 10–18)"}
SIZE_CLASSES = ("edge", "one size", "core")       # in the Turkish labels' order (kenar < tek beden < çekirdek)
COUNTS = ["demand_days", "available_days", "demand", "unmet_demand"]
FIELDS = ["slice", "group", "line", "half", "size_class", "in_window", "week"]
# The slices in the order of their Turkish names (hafta < lansman < line_beden < line_yari)
SLICE_ORDER = ("week", "launch", "line_size", "line_half")
_LINES = order.LABELS["line"]
# The Turkish half labels sort "second" before "first" (ikinci < ilk)
_HALF_RANK = {HALVES["second"]: 0, HALVES["first"]: 1}


def _line_rank(line: str) -> tuple:
    return (_LINES.index(line), "") if line in _LINES else (len(_LINES), line)


def group_key(label: str) -> tuple:
    """Sort key of a diagnosis group label: the order of its Turkish label as text (module
    note). Within each slice: the launch groups (AW25 wave 1, the lines, the groups launched
    in the window by age, earlier seasons); line × half (the line, then the second half
    before the first); line × size class (the line, then edge, one size, core); the weeks by
    number. A label it does not know sorts last, as text."""
    label = str(label)
    if label == WAVE_1:
        return (0,)
    if label in _LINES:
        return (1, *_line_rank(label))
    if label.startswith(LAUNCHED) and label[len(LAUNCHED):] in AGE_GROUPS:
        return (2, AGE_GROUPS.index(label[len(LAUNCHED):]))
    if label == EARLIER:
        return (3,)
    line, sep, rest = label.partition(" · ")
    if sep and rest in _HALF_RANK:
        return (4, *_line_rank(line), _HALF_RANK[rest])
    if sep and rest in SIZE_CLASSES:
        return (5, *_line_rank(line), SIZE_CLASSES.index(rest))
    if label.startswith("week "):
        return (6, label)
    return (9, label)


def slice_key(name: str) -> tuple:
    return (SLICE_ORDER.index(name), "") if name in SLICE_ORDER else (len(SLICE_ORDER), str(name))


def sort_groups(labels) -> list:
    """Distinct group labels in the Turkish order (`sorted(set(...))` of the Turkish code)."""
    return sorted(set(labels), key=group_key)


def _sort_slices(df: pd.DataFrame) -> pd.DataFrame:
    """Rows by (slice, group) in the Turkish order (the pairs are unique)."""
    k = pd.Series([(slice_key(a), group_key(b)) for a, b in zip(df["slice"], df["group"])], index=df.index)
    pos = sorted(range(len(df)), key=lambda i: k.iloc[i])
    return df.iloc[pos].reset_index(drop=True)


def launch_group(line, season, launch_date, date_) -> tuple[np.ndarray, np.ndarray]:
    """(label, in_window) arrays. AW25 Collection launched in the window (waves 2–3)
    "launched in the window, … since launch" (age by `date_`: 0–13 / 14–27 / 28+); earlier
    ones "AW25 wave 1"; other Collection "earlier seasons"; NOS / Basic / Outlet by the line
    name. The initial allocation is Lumoda's in every arm: the arms differ only in the new
    launches' replenishment."""
    line = np.asarray(line).astype(str)
    launch = pd.to_datetime(pd.Series(np.asarray(launch_date)))
    col = line == "Collection"
    aw25 = np.asarray(season).astype(str) == "AW25"
    inside = col & aw25 & (launch >= _ts(GAME_START)).to_numpy()
    age = (pd.to_datetime(pd.Series(np.asarray(date_))) - launch).dt.days.to_numpy()
    age_g = np.where(age < 14, AGE_GROUPS[0], np.where(age < 28, AGE_GROUPS[1], AGE_GROUPS[2]))
    label = np.where(inside, np.char.add(LAUNCHED, age_g.astype(str)),
                     np.where(col & aw25, WAVE_1, np.where(col, EARLIER, line)))
    return label.astype(str), inside


def product_groups(product: pd.DataFrame) -> pd.DataFrame:
    """Indexed by product_id: line, season, launch date, size class (`size_class`: core size
    order 2–4, edge, one size)."""
    u = product.copy()
    u["product_id"] = u["product_id"].astype(str)
    one = (u["size_set"].astype(str) == "One Size").to_numpy()
    u["size_class"] = np.where(one, "one size", np.where(u["size_order"].isin(CORE).to_numpy(), "core", "edge"))
    return u.set_index("product_id")[["line", "season_code", "size_class", "launch_date", "option_id", "wave"]]


def diagnosis_table(truth: pd.DataFrame, groups: pd.DataFrame, start: date = GAME_START) -> pd.DataFrame:
    """`truth` (window, physical): per slice × group the demand cell-days (`demand_days`), the
    available cell-days (`available_days`), `demand`, `unmet_demand`; the group's fields
    (`line`, `half` "first"/"second", `size_class`, `in_window`, `week` 0…) explicitly.
    Slices: `launch` (`launch_group`, age by the row's day), `line_half` (the window's first /
    second half: weeks 0–8 / 9+), `line_size`, `week`. Rows in the Turkish order of (slice,
    group)."""
    uid = truth["product_id"].astype(str)
    line = uid.map(groups["line"]).to_numpy().astype(str)
    label, in_window = launch_group(line, uid.map(groups["season_code"]).to_numpy(),
                                    uid.map(groups["launch_date"]).to_numpy(), truth["date"].to_numpy())
    size_class = uid.map(groups["size_class"]).to_numpy().astype(str)
    week = ((truth["date"] - _ts(start)).dt.days // 7).to_numpy()
    half = np.where(week < 9, "first", "second")
    demand = truth["demand"].to_numpy(dtype=np.int64)
    own = truth["own_sales"].to_numpy(dtype=np.int64)
    count = {"demand_days": demand > 0, "available_days": (demand > 0) & (own > 0), "demand": demand,
             "unmet_demand": truth["unmet_demand"].to_numpy(dtype=np.int64)}
    n = len(truth)
    blank, none_, no = np.full(n, ""), np.full(n, -1), np.zeros(n, dtype=bool)
    launch_line = np.where(np.isin(label, ["NOS", "Basic", "Outlet"]), line, "Collection")
    half_label = pd.Series(half).map(HALVES).to_numpy().astype(str)
    slices = {
        "launch": dict(group=label, line=launch_line, half=blank, size_class=blank, in_window=in_window, week=none_),
        "line_half": dict(group=np.char.add(np.char.add(line, " · "), half_label), line=line, half=half,
                          size_class=blank, in_window=no, week=none_),
        "line_size": dict(group=np.char.add(np.char.add(line, " · "), size_class), line=line, half=blank,
                          size_class=size_class, in_window=no, week=none_),
        "week": dict(group=np.char.add("week ", np.char.zfill((week + 1).astype(str), 2)), line=blank, half=blank,
                     size_class=blank, in_window=no, week=week),
    }
    parts = []
    for name, f in slices.items():
        df = pd.DataFrame({**f, **count})
        # integer sums: the group order does not change them; the rows are put in the Turkish
        # order below
        t = df.groupby(["group", "line", "half", "size_class", "in_window", "week"], sort=False)[COUNTS].sum().reset_index()
        parts.append(t.assign(slice=name))
    out = pd.concat(parts, ignore_index=True)
    out[COUNTS] = out[COUNTS].astype(np.int64)
    return _sort_slices(out[FIELDS + COUNTS])


def pair_broken(run_, E: Axis, date_) -> tuple[np.ndarray, np.ndarray]:
    """(in_stock [OC], broken [OC]): in `date_` morning's snapshot, with
    `metrics.broken_pairs`' definition (the responsible pair universe; one of the core sizes
    in the pair's assortment at 0)."""
    from warehouse_to_store import metrics

    st = _read(run_, "stock", ["date", "store_id", "product_id", "units"], date_, date_)
    stock_c = metrics._stock_c(st, E.idx, E.C)
    universe = metrics.pair_universe(E.w, E.h, _ts(date_))
    oc = E.h.pair
    pair = np.bincount(oc, universe, minlength=E.OC) > 0
    in_stock = pair & (np.bincount(oc, np.where(universe, stock_c, 0), minlength=E.OC) > 0)
    core = universe & np.isin(E.h.sku_size[E.h.cell_sku], metrics.CORE_SIZES)
    missing = np.bincount(oc, core & (stock_c <= 0), minlength=E.OC) > 0
    return in_stock, in_stock & missing


def broken_table(run_, E: Axis, mid, last) -> pd.DataFrame:
    """Broken pairs by the diagnosis groups: `launch` (the last snapshot; age by that day) and
    `line_half` (the first half `mid` snapshot = the end of week 9, the second half the
    `last` snapshot). Columns: slice, group, in_stock, broken."""
    o = E.w.options
    op = E.h.pair_option
    line = o["line"].to_numpy().astype(str)[op]
    parts = []
    for half, date_ in (("first", mid), ("second", last)):
        in_stock, broken = pair_broken(run_, E, date_)
        group = np.char.add(np.char.add(line, " · "), HALVES[half])
        parts.append(pd.DataFrame({"slice": "line_half", "group": group, "in_stock": in_stock, "broken": broken}))
        if half == "second":
            label, _ = launch_group(line, o["season_code"].to_numpy()[op], o["launch_date"].to_numpy()[op],
                                    np.full(len(op), _ts(date_).to_datetime64()))
            parts.append(pd.DataFrame({"slice": "launch", "group": label, "in_stock": in_stock, "broken": broken}))
    df = pd.concat(parts, ignore_index=True)
    t = df.groupby(["slice", "group"], sort=False)[["in_stock", "broken"]].sum().astype(np.int64).reset_index()
    return _sort_slices(t)


def group_contribution(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """The availability gap (a − b, points) split by group: since availability = Σ_g share_g ×
    avail_g (share = the group's share of the demand cell-days), contribution_g =
    share^a_g avail^a_g − share^b_g avail^b_g and Σ contribution = the total gap (the two arms'
    demand cell-days differ a little; each arm's share from itself). Input: one slice's
    `diagnosis_table` rows. Groups in the Turkish order (`group_key`)."""
    def ratio(t):
        t = t.set_index("group")
        share = t["demand_days"] / t["demand_days"].sum()
        avail = t["available_days"] / t["demand_days"].where(t["demand_days"] > 0)
        return share, avail.fillna(0.0)

    sa, aa = ratio(a)
    sb, ab = ratio(b)
    gr = sort_groups(set(sa.index) | set(sb.index))
    sa, aa, sb, ab = (x.reindex(gr).fillna(0.0) for x in (sa, aa, sb, ab))
    out = pd.DataFrame({"group": gr, "share_a": sa.to_numpy(), "avail_a": 100 * aa.to_numpy(), "share_b": sb.to_numpy(),
                        "avail_b": 100 * ab.to_numpy(), "contribution": 100 * (sa * aa - sb * ab).to_numpy()})
    f = [c for c in FIELDS if c not in ("slice", "group") and c in a.columns]
    if f:
        attr = pd.concat([a, b])[["group"] + f].drop_duplicates("group")
        out = out.merge(attr, on="group", how="left")
    return out


def mean_store_stock(run_, start: date = GAME_START, end: date = GAME_END) -> float:
    """The mean physical store stock of the window Mondays (the morning snapshot)."""
    st = _read(run_, "stock", ["date", "store_id", "units"], start, end)
    st = st[(st["store_id"].astype(str) != ONLINE).to_numpy()]
    return float(st.groupby(st["date"].dt.normalize())["units"].sum().mean())


def nb_dc(run_, nb: set[str], start: date = GAME_START, end: date = GAME_END) -> pd.DataFrame:
    """The Monday DC stock of the NOS + Basic SKUs: date, units, empty_share (the share of SKUs
    at 0)."""
    d = _read(run_, "dc_stock", ["date", "product_id", "units"], start, end)
    d = d[d["product_id"].astype(str).isin(nb).to_numpy() & (d["date"].dt.weekday == 0).to_numpy()]
    g = d.groupby(d["date"].dt.normalize())
    return pd.DataFrame({"units": g["units"].sum(), "empty_share": g["units"].apply(lambda s: float((s <= 0).mean()))}
                        ).reset_index().rename(columns={"index": "date"})


# ---------------------------------------------------------------------------
# DC
# ---------------------------------------------------------------------------


def initial_buy(run_) -> pd.DataFrame:
    """The initial buy (purchase order `initial`) of the AW25 seasonal options, per line:
    option count, units."""
    sp = _read(run_, "purchase_order", ["type", "option_id", "product_id", "units"])
    sp = sp[(sp["type"].astype(str) == "initial").to_numpy()].astype({"product_id": str, "option_id": str})
    u = _read(run_, "product", ["product_id", "line", "season_code"]).astype({"product_id": str})
    sp = sp.merge(u, on="product_id", how="left")
    sp = sp[(sp["season_code"] == "AW25").to_numpy()]
    return sp.groupby("line").agg(options=("option_id", "nunique"), units=("units", "sum")).reset_index()


def season_plan(E: Axis, season: str = "AW25") -> pd.DataFrame:
    """The season plan of the season's seasonal options (the world's plan summary: launch to
    markdown, both channels; the base of the demand forecast the buy level applies to), per
    line: option count, plan units."""
    o = E.w.options.reset_index(drop=True)
    tot = np.asarray(E.w.plan_daily).sum(axis=1)
    N, O = tot.shape
    cum = np.vstack([np.zeros((1, O)), np.cumsum(tot, axis=0)])
    i = np.arange(O)
    launch = np.clip(o["launch_day"].to_numpy(dtype=np.int64), 0, N)
    md = np.clip(o["markdown_day"].to_numpy(dtype=np.int64), 0, N)
    plan = cum[md, i] - cum[launch, i]
    sel = o["seasonal"].to_numpy(dtype=bool) & (o["season_code"] == season).to_numpy()
    df = pd.DataFrame({"line": o["line"].to_numpy()[sel], "plan": plan[sel]})
    return df.groupby("line").agg(options=("plan", "size"), plan=("plan", "sum")).reset_index()


def dc_end(run_, end: date = GAME_END) -> pd.DataFrame:
    """The DC stock on the window's last day, per line: units, SKU count, SKUs at 0."""
    d = _read(run_, "dc_stock", ["date", "product_id", "units"], end, end)
    u = _read(run_, "product", ["product_id", "line"])
    d = d.assign(line=d["product_id"].astype(str).map(
        u.assign(product_id=u["product_id"].astype(str)).set_index("product_id")["line"]))
    return d.groupby("line").agg(units=("units", "sum"), skus=("product_id", "size"),
                                 empty=("units", lambda s: int((s <= 0).sum()))).reset_index()


def recall_inflow(run_, start, end) -> int:
    """The `recall` shipments arriving at the DC in `(start, end]` (units)."""
    sv = _read(run_, "shipment", ["arrival_date", "destination", "units", "type"], _ts(start) + pd.Timedelta(days=1),
               end, column="arrival_date")
    m = (sv["type"].astype(str) == "recall").to_numpy() & (sv["destination"].astype(str) == DC).to_numpy()
    return int(sv["units"].to_numpy()[m].sum())


# ---------------------------------------------------------------------------
# The published world (DATA, story)
# ---------------------------------------------------------------------------


@dataclass
class Published:
    stores: pd.DataFrame
    active_options: pd.DataFrame        # line, option count
    repl: pd.DataFrame                  # line: units, pairs (store–option), rows
    arrival: pd.DataFrame               # days → units
    last7: dict                         # the 7 days before the first Monday: pairs, units
    initial_allocation: int             # the initial allocation units in the window (physical)
    nb_dc: pd.DataFrame                 # the NOS/Basic Monday DC stock
    packs: pd.DataFrame                 # pack_id, size_set, units (the carton contents)
    cal_mean: float                     # the weekly mean replenishment in the calibration window (the cap's input)
    story_dc: dict = field(default_factory=dict)


def build_published(scene: dict | None) -> Published:
    con = source.connect()
    try:
        start, end = GAME_START, GAME_END
        stores = source.physical_stores(con)
        active = source.active_options(con, start, end).groupby("line").size().rename("options").reset_index()
        repl = con.execute("""
            select u.line::varchar as line, sum(s.units)::bigint as units,
                   count(distinct s.destination::varchar || '|' || u.option_id::varchar) as pairs, count(*) as rows
            from shipment s join product u using (product_id) join store m on m.store_id::varchar = s.destination::varchar
            where s.type::varchar = 'replenishment' and m.type::varchar <> 'Online'
              and s.date::date between ? and ?
            group by 1 order by 1""", [start, end]).df()
        arrival = con.execute("""
            select datediff('day', s.date::date, s.arrival_date::date)::int as days, sum(s.units)::bigint as units
            from shipment s join store m on m.store_id::varchar = s.destination::varchar
            where s.type::varchar = 'replenishment' and m.type::varchar <> 'Online' and s.arrival_date is not null
              and s.date::date between ? and ?
            group by 1 order by 1""", [start, end]).df()
        cs = shared_source.clean_sales(con)
        last7 = con.execute(f"""
            with h as (select s.store_id::varchar as m, u.option_id::varchar as o, sum(s.units) as units
                       from {cs} s join product u using (product_id)
                       where s.units > 0 and s.store_id::varchar <> '{ONLINE}'
                         and s.date::date between ? and ?
                       group by 1, 2)
            select count(*) as pairs, sum(units)::bigint as units from h""",
                            [start - timedelta(days=7), start - timedelta(days=1)]).df().iloc[0]
        first = con.execute("""
            select coalesce(sum(s.units), 0)::bigint from shipment s join store m on m.store_id::varchar = s.destination::varchar
            where s.type::varchar = 'initial_allocation' and m.type::varchar <> 'Online' and s.date::date between ? and ?""",
                            [start, end]).fetchone()[0]
        nb = con.execute("""
            select d.date::date as date, sum(d.units)::bigint as units, avg(case when d.units <= 0 then 1 else 0 end) as empty_share
            from dc_stock d join product u using (product_id)
            where u.line::varchar in ('NOS', 'Basic') and d.date::date between ? and ? and dayofweek(d.date) = 1
            group by 1 order by 1""", [start, end]).df()
        # pack ids PK01 … keep the Turkish PKT01 … numbering: the same order as text
        packs = con.execute("select pack_id::varchar as pack_id, size_set::varchar as size_set, "
                            "sum(units)::int as units, string_agg(units::varchar, '-' order by size_order) as distribution "
                            "from pack group by 1, 2 order by 1").df()
        from warehouse_to_store import calibration

        cal_n = calibration._monday_count(constants.CAL_START, constants.CAL_END)
        cal_mean = float(source.weekly_replenishment(con, constants.CAL_START, constants.CAL_END)["units"].sum()) / cal_n
        y = Published(stores=stores, active_options=active, repl=repl, arrival=arrival,
                      last7={"pairs": int(last7["pairs"]), "units": int(last7["units"])}, initial_allocation=int(first),
                      nb_dc=nb, packs=packs, cal_mean=cal_mean)
        if scene:
            sku, oid = scene["sku"], scene["option_id"]
            p = _ts(scene["monday"])
            for label, day in (("monday", p), ("next_day", p + pd.Timedelta(days=1))):
                r = con.execute("""
                    select coalesce(sum(case when d.product_id::varchar = ? then d.units end), 0)::bigint,
                           coalesce(sum(d.units), 0)::bigint
                    from dc_stock d join product u using (product_id)
                    where u.option_id::varchar = ? and d.date::date = ?""", [sku, oid, day.date()]).fetchone()
                y.story_dc[label] = {"sku": int(r[0]), "option": int(r[1])}
            # the destinations in canonical order (the Turkish `order by` sorts the store ids as text)
            sv = con.execute(f"""
                select s.destination::varchar as store_id, sum(s.units)::bigint as units from shipment s
                where s.type::varchar = 'replenishment' and s.product_id::varchar = ? and s.date::date = ?
                group by 1 order by {ordering.location_sql('s.destination::varchar')}""", [sku, p.date()]).df()
            y.story_dc["shipped"] = dict(zip(sv["store_id"], sv["units"].astype(int)))
    finally:
        con.close()
    return y


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    game: dict
    paths: dict
    cal: dict
    story: dict
    equality: dict
    published: Published
    on_sale: dict                       # Monday → physical pairs on sale (the buy 1.0 world)
    factors: dict
    target: dict                        # run name → TargetResult
    first: FirstMonday
    diagnosis: dict                     # run name → diagnosis_table
    broken: dict                        # run name → broken_table
    mean_stock: dict                    # run name → mean store stock
    nb_dc: dict                         # run name → nb_dc
    initial_buy: dict                   # buy level → initial_buy table
    plan: pd.DataFrame                  # the season plan of the AW25 seasonal options (line)
    ledger_start: dict                  # buy level → first-Monday ledger items
    dc_end: dict                        # run name → dc_end
    rec: pd.DataFrame                   # rule_ref's Monday reconciliation items
    recall: dict                        # (previous, Monday) → recall inflow, rule_ref
    demo: dict                          # scenarios.build() output
    measure_code: str
    paths_code: str
    opened: list
    path_runs: int
    forecast_parameters: dict
    forecast_summary: dict              # output/forecast/path0_summary.json (training and validation summary)
    bf_week: int                        # Black Friday's window week (from 0; from the calendar)


def prepare(output: Path = OUTPUT) -> ReportData:
    """Every input (from the cache; the engine does not run). A missing or invalid run
    `RuntimeError`."""
    import scenarios

    gm = _json(Path(output) / "game.json")
    pt = _json(Path(output) / "paths.json")
    cal = _json(Path(output) / "calibration.json")
    st = _json(Path(output) / "story.json")
    eq = _json(Path(output) / "equality.json")
    cache = Cache(gm["runs"])
    # the path 0 records are the same runs as game.json (the paths use the grid's key on path 0)
    E = build_axis()
    on_sale = {p: int(E.pairs_on_sale(p).sum()) for p in mondays()}

    ref = cache.open("rule_ref")
    factors = special_day_factors(ref, E)
    target = {}
    for name in TARGET_RUNS:
        k = ref if name == "rule_ref" else cache.open(name)
        g = k.meta["policies"]["replenishment"]["parameters"]["settings"]["safety_stock"]
        target[name] = rebuild_target(k, E, factors, need.SafetyStock(g["family"], float(g["value"])))
        del k
    logged_first = {}
    forecaster_identity = None
    for name in ("forecast_ref", "forecast_floor_ref"):
        k = cache.open(name)
        logged_first[name] = float(policy.week_table(k)["target_units"].iloc[0])
        fk = k.meta["policies"]["replenishment"]["parameters"]["forecaster"]
        if forecaster_identity not in (None, fk):
            raise RuntimeError("the forecast arms' forecasters differ")
        forecaster_identity = fk
        del k
    ss_ref = ref.meta["policies"]["replenishment"]["parameters"]["settings"]["safety_stock"]
    first = first_monday_lgbm(ref, E, factors, need.SafetyStock(ss_ref["family"], float(ss_ref["value"])),
                              Path(output) / "forecast" / "path0.json", logged_first["forecast_ref"],
                              logged_first["forecast_floor_ref"])
    if first.forecaster != forecaster_identity:
        raise RuntimeError("output/forecast/path0.json's identity differs from the forecast runs'")
    fsum = _json(Path(output) / "forecast" / "path0_summary.json")
    if fsum.get("identity") != forecaster_identity:
        raise RuntimeError("output/forecast/path0_summary.json belongs to another forecaster")

    groups = product_groups(_read(ref, "product", ["product_id", "option_id", "line", "season_code", "wave",
                                                   "launch_date", "size_set", "size_order"]))
    nb = set(groups.index[groups["line"].isin(["NOS", "Basic"]).to_numpy()])
    diagnosis, broken, mean_stock, nbd = {}, {}, {}, {}
    mon = mondays()
    mid_photo, last_photo = mon[9], mon[-1]          # the end of week 9 (the 10th Monday morning) and the last snapshot
    for name in DIAGNOSIS_ARMS:
        k = cache.open(name, logs=False)
        g = _read(k, "truth", ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand"],
                  GAME_START, GAME_END)
        g = g[(g["store_id"].astype(str) != ONLINE).to_numpy()].reset_index(drop=True)
        diagnosis[name] = diagnosis_table(g, groups)
        del g
        broken[name] = broken_table(k, E, mid_photo, last_photo)
        if name in ("lumoda_unconstrained",) + FRONTIER_ARMS:
            mean_stock[name] = mean_store_stock(k)
            nbd[name] = nb_dc(k, nb)

    buy_t, ledger_start = {}, {}
    for buy, name in BUY_RUNS.items():
        k = ref if name == "rule_ref" else cache.open(name)
        buy_t[buy] = initial_buy(k)
        h0 = policy.week_table(k).iloc[0]
        ledger_start[buy] = {a: float(h0[a]) for a in ("rec_closed_cartons", "rec_closed_units", "rec_loose_units")}
    dc_e = {name: dc_end(ref if name == "rule_ref" else cache.open(name, logs=False))
            for name in ("rule_ref", "rule_a040_priority_cover", "lumoda_ref")}
    rec = policy.week_table(ref)
    pm = [_ts(t) for t in rec["date"]]
    recall = {(a, b): recall_inflow(ref, a, b) for a, b in zip(pm[:-1], pm[1:])}

    # the paths' runs (path p > 0 with the `p<p>_` prefix): in the cache and with today's code
    path_record = {(arm if int(p) == 0 else f"p{p}_{arm}"): {"key": e["key"]}
                   for p, yv in pt["paths"].items() for arm, e in yv["runs"].items()}
    cache_paths = Cache(path_record, current=cache.current)
    for name in sorted(path_record):
        cache_paths.open(name, logs=False)

    demo = scenarios.build(gm, cache=cache.folder)
    pub = build_published(st.get("scene"))
    return ReportData(game=gm, paths=pt, cal=cal, story=st, equality=eq, published=pub, on_sale=on_sale,
                      factors=factors, target=target, first=first, diagnosis=diagnosis, broken=broken,
                      mean_stock=mean_stock, nb_dc=nbd, initial_buy=buy_t, plan=season_plan(E),
                      ledger_start=ledger_start, dc_end=dc_e, rec=rec, recall=recall, demo=demo,
                      measure_code=game.measure_code(_cal_object(cal), game.Setup()),
                      paths_code=paths_module.code_digest(), opened=sorted(cache.opened | cache_paths.opened),
                      path_runs=len(path_record), forecast_parameters=dict(forecast.PARAMETERS),
                      forecast_summary=fsum, bf_week=bf_week(E))


def bf_week(E: Axis) -> int:
    """The window week of the Black Friday day (week 0 = 7 days from the first decision
    Monday)."""
    t = E.w.calendar
    d = pd.to_datetime(t["date"]).dt.normalize()
    m = t["is_black_friday"].to_numpy(dtype=bool) & ((d >= _ts(GAME_START)) & (d <= _ts(GAME_END))).to_numpy()
    days = d[m]
    if len(days) != 1:
        raise RuntimeError(f"one Black Friday day was expected in the window: {len(days)}")
    return int((days.iloc[0] - _ts(GAME_START)).days // 7)


def _cal_object(cal: dict):
    from warehouse_to_store import calibration

    return calibration.from_dict(cal)
