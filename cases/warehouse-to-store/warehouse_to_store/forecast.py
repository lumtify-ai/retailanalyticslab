"""The LightGBM forecaster (v4): one global Poisson model, trained once before the game
window; on every decision Monday it forecasts next week's sales per store–option pair
from features built from its own world's history.

**One feature function, two paths.** `feature_table(sales, in_stock, cell_map,
attributes, decision_day)` reads two `[day, C]` matrices:

    offline   `source.daily_sales_matrix` / `daily_in_stock_matrix`; row 0 =
              `OFFLINE_START` (the first day of the published tables, 2023-01-01)
    online    `View.sales_history` / `in_stock_history`; row 0 = the world's day 0
              (the first row of `w.calendar`, 2022-07-04), number of rows = today

The same calendar day is a different row index on the two paths (181 days apart in
the FULL and SMALL worlds). One place builds the alignment: `build_attributes(w,
cell_map, start)` takes the date of the matrix's row 0 (`start`), cuts the calendar
from that day and turns a date into a row with `Attributes.row(date)`. The online path
goes through `view_features(view, ...)` and checks the alignment on every call
(`row(view.date) == view.day`).

**Time** (the same contract as `need`, Ruling R14). The decision day `k` (Monday
morning) and the rows after it are not read; the observed week is `[k−7, k−1]`. The
forecast week is the same as the numerator of the rule's week factor: `[k+1, k+7]`
(from one delivery to the next). The calendar (holidays, Black Friday) is announced in
advance, so it may look at `[k+1, k+7]`.

**Features** (v2's, with v4 fields; one row per pair, cell-map order):

    lag1..lag4    sales of the last 1..4 weeks (lag1 = [k−7, k−1])
    mean4, mean8  weekly mean of the last 4 / 8 weeks
    chain_lag1    the lag1 total of every physical pair (the chain's week)
    in_stock_days the pair's in-stock days in [k−7, k−1] (`need.in_stock_days`: a day
                  any size was in stock or sold). Not in v2: it tells the tree whether
                  lag1 = 0 means "no demand" or "empty shelf"
    line, category, store_type
                  pandas `category`; the category lists are fixed from all the world's
                  values (the same codes from call to call), in canonical order (the
                  Turkish edition's sorted labels: LightGBM bins a categorical feature
                  by its codes)
    holiday_days  public holidays in [k+1, k+7] (BF excluded)
    bf_days       Black Friday days in [k+1, k+7] (in the v4 calendar BF is also
                  `is_holiday`; its traffic is the opposite of a holiday, counted
                  separately — Ruling R12)

**Training** (`training_set`, `train_offline`): every Monday `k` before `end_day` (with
8 weeks of lag history and a target week ending `k+7 < end_day`); target = sales of
`[k+1, k+7]`. The rows are the physical pairs (masked in the online arms, R14) with at
least one in-stock day in the target week: the sales of a week with no in-stock day
say nothing about demand (censoring). The hyperparameters are v2's choice
(`PARAMETERS`: `num_leaves=31`, 400 trees); no reselection.

**Identity** (`Forecaster.freeze`, `identity`): the SHA-256 of
`booster.model_to_string()` + the canonical JSON of the parameters; not the pickle
bytes (RPT's lesson on pickle identity: the run cache broke between processes). The
policy puts this identity in its `parameters()` (the engine key).

This module does not import `perakende_veri`, `warehouse_to_store.engine` or the
referee; it reads only the world's public fields (`calendar`, `stores`).
"""

import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from retail_analytics import order

from . import source
from .constants import TRAINING_END
from .need import in_stock_days, weekly
from .source import CellMap

# The first day of the published tables (and of the `source` matrices on the offline path)
OFFLINE_START = date(2023, 1, 1)

FEATURES = [
    "lag1", "lag2", "lag3", "lag4", "mean4", "mean8", "chain_lag1", "in_stock_days",
    "line", "category", "store_type", "holiday_days", "bf_days",
]
CATEGORICAL = ["line", "category", "store_type"]
HISTORY_WEEKS = 8          # the longest lag window (mean8)

# Chosen from v2's grid (num_leaves {15, 31} × trees {200, 400}); not reselected
PARAMETERS = {"num_leaves": 31, "n_estimators": 400, "learning_rate": 0.05, "min_child_samples": 50}
_LGBM_FIXED = {
    "objective": "poisson",
    "seed": 0,
    "deterministic": True,
    "num_threads": 1,
    "verbosity": -1,
    "force_row_wise": True,
}


# ---------------------------------------------------------------------------
# Attributes and calendar alignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Attributes:
    """The pair's fixed attributes and a calendar aligned with the matrix's rows.

    start        the date of the matrix's row 0 (Timestamp)
    line, category, store_type
                 [pairs] pandas Categorical, the category list is all the world's values
    holiday, bf  [day] bool, row `i` = day `start + i` (holiday: public holiday, BF excluded)
    """

    start: pd.Timestamp
    line: pd.Categorical
    category: pd.Categorical
    store_type: pd.Categorical
    holiday: np.ndarray
    bf: np.ndarray

    def row(self, d) -> int:
        """The row index of the date in this matrix."""
        return int((pd.Timestamp(d).normalize() - self.start).days)


def _fixed_categorical(values: np.ndarray, universe, kind: str) -> pd.Categorical:
    # The categories in canonical order: the Turkish edition sorts its labels as text,
    # and the codes are LightGBM's categorical bins
    return pd.Categorical(np.asarray(values).astype(str),
                          categories=order.sort(kind, set(np.asarray(universe).astype(str))))


def build_attributes(w, cell_map: CellMap, start) -> Attributes:
    """Attributes from the public fields of world `w` (`calendar`, `stores`) and the
    cell map; the calendar is cut so that its row 0 is `start` (the matrix's first day).

    For the offline matrix `start = OFFLINE_START`; for the `View` the world's day 0
    (the first value of `w.calendar.date`; `view_attributes`)."""
    start = pd.Timestamp(start).normalize()
    calendar = w.calendar
    dates = pd.DatetimeIndex(calendar["date"]).normalize()
    if (dates[1:] - dates[:-1] != pd.Timedelta(days=1)).any():
        raise ValueError("the calendar must be consecutive days")
    i0 = int((start - dates[0]).days)
    if not 0 <= i0 < len(dates):
        raise ValueError(f"the calendar {dates[0].date()}..{dates[-1].date()} does not cover the "
                         f"matrix start ({start.date()})")
    bf = calendar["is_black_friday"].to_numpy(dtype=bool)[i0:]
    holiday = calendar["is_holiday"].to_numpy(dtype=bool)[i0:] & ~bf
    store_type = w.stores["type"].to_numpy().astype(str)
    return Attributes(
        start=start,
        line=_fixed_categorical(cell_map.line[cell_map.pair_option], cell_map.line, "line"),
        category=_fixed_categorical(cell_map.option_category[cell_map.pair_option],
                                    cell_map.option_category, "category"),
        store_type=_fixed_categorical(store_type[cell_map.pair_store], store_type, "store_type"),
        holiday=holiday, bf=bf,
    )


def view_attributes(w, cell_map: CellMap) -> Attributes:
    """The attributes of the `View` matrices (row 0 = the world's day 0)."""
    return build_attributes(w, cell_map, w.calendar["date"].iloc[0])


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def feature_table(
    sales: np.ndarray, in_stock: np.ndarray, cell_map: CellMap, attributes: Attributes, decision_day: int
) -> pd.DataFrame:
    """One row per pair (cell-map order), columns `FEATURES`.

    `sales` / `in_stock` `[day, C]`; row `decision_day` and later are not read (they may
    be missing: the `View` history is exactly `decision_day` rows). Calendar features
    `[decision+1, decision+7]`."""
    if decision_day + 8 > len(attributes.holiday):
        raise ValueError(f"the calendar does not cover day decision_day+7 ({decision_day + 7})")
    week = weekly(sales, cell_map, decision_day, HISTORY_WEEKS)   # (8, pairs), newest in the last row
    lag1 = week[-1]
    P = len(lag1)
    ahead = slice(decision_day + 1, decision_day + 8)
    df = pd.DataFrame({
        "lag1": lag1,
        "lag2": week[-2],
        "lag3": week[-3],
        "lag4": week[-4],
        "mean4": week[-4:].mean(axis=0),
        "mean8": week.mean(axis=0),
        "chain_lag1": np.full(P, lag1[~cell_map.pair_online].sum()),
        "in_stock_days": in_stock_days(in_stock, sales, cell_map, decision_day, 7),
        "line": attributes.line,
        "category": attributes.category,
        "store_type": attributes.store_type,
        "holiday_days": np.full(P, float(attributes.holiday[ahead].sum())),
        "bf_days": np.full(P, float(attributes.bf[ahead].sum())),
    })
    return df[FEATURES]


def view_features(view, cell_map: CellMap, attributes: Attributes) -> pd.DataFrame:
    """The online path: `feature_table` from the `View`'s history (decision day
    `view.day`). `attributes` must be `view_attributes(w, cell_map)`; the alignment is
    checked."""
    if attributes.row(view.date) != int(view.day):
        raise ValueError(f"the attribute calendar is not aligned with the View: "
                         f"{pd.Timestamp(view.date).date()} row {attributes.row(view.date)}, "
                         f"view day {view.day}")
    return feature_table(view.sales_history, view.in_stock_history, cell_map, attributes, int(view.day))


def target_week(sales: np.ndarray, cell_map: CellMap, decision_day: int) -> np.ndarray:
    """float[pairs]: sales of `[decision+1, decision+7]` (the training and validation
    target)."""
    return weekly(sales, cell_map, decision_day + 8, 1)[0]


def training_mondays(attributes: Attributes, end_day: int) -> list[int]:
    """Training decision days: Mondays with `HISTORY_WEEKS` weeks of history in the
    matrix (`k ≥ 56`) whose target week ends before `end_day` (`k + 7 < end_day`)."""
    first = HISTORY_WEEKS * 7
    monday0 = (-attributes.start.dayofweek) % 7          # the matrix's first Monday
    first += (monday0 - first) % 7
    return list(range(first, end_day - 7, 7))


def training_set(
    sales: np.ndarray, in_stock: np.ndarray, cell_map: CellMap, attributes: Attributes, end_day: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """(X, y): at every `k` of `training_mondays` the features of the physical pairs and
    the sales of `[k+1, k+7]`; a row with no in-stock day in the target week drops. No
    row of `end_day` or later is read."""
    physical = ~cell_map.pair_online
    X_parts, y_parts = [], []
    for k in training_mondays(attributes, end_day):
        observable = physical & (in_stock_days(in_stock, sales, cell_map, k + 8, 7) > 0)
        X_parts.append(feature_table(sales, in_stock, cell_map, attributes, k)[observable])
        y_parts.append(target_week(sales, cell_map, k)[observable])
    if not X_parts:
        return feature_table(sales, in_stock, cell_map, attributes, 0).iloc[:0], np.zeros(0)
    return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def poisson_deviance(y: np.ndarray, prediction: np.ndarray) -> float:
    """Mean Poisson deviance; the prediction is clipped below at 1e-6."""
    y = np.asarray(y, dtype=float)
    t = np.clip(np.asarray(prediction, dtype=float), 1e-6, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / t) - (y - t), t)
    return float(2.0 * term.mean())


def _canonical(parameters: dict) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, eq=False)
class Forecaster:
    """A trained model and its parameters. `identity` from content (module note)."""

    model: lgb.Booster
    parameters: dict
    _identity: str | None = None

    @classmethod
    def fit(cls, X: pd.DataFrame, y: np.ndarray, parameters: dict = PARAMETERS) -> "Forecaster":
        """The columns of `X` must be `FEATURES`; if the target sums to 0 (Poisson
        rejects it) ValueError."""
        if list(X.columns) != FEATURES:
            raise ValueError(f"the columns of X must be FEATURES: {list(X.columns)}")
        y = np.asarray(y, dtype=float)
        if len(y) == 0 or y.sum() <= 0:
            raise ValueError("the training target is empty or all zero")
        p = {k: parameters[k] for k in ("num_leaves", "learning_rate", "min_child_samples")}
        data = lgb.Dataset(X, label=y, categorical_feature=CATEGORICAL, free_raw_data=True)
        model = lgb.train({**p, **_LGBM_FIXED}, data, num_boost_round=int(parameters["n_estimators"]))
        return cls(model=model, parameters=dict(parameters))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """float[len(X)] ≥ 0, finite."""
        if list(X.columns) != FEATURES:
            raise ValueError(f"the columns of X must be FEATURES: {list(X.columns)}")
        t = np.asarray(self.model.predict(X), dtype=float)
        return np.clip(np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    def _digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.model.model_to_string().encode("utf-8"))
        h.update(b"\0")
        h.update(_canonical(self.parameters).encode("utf-8"))
        return h.hexdigest()

    @property
    def identity(self) -> str:
        """Content digest (SHA-256 hex): the stored one if frozen, computed otherwise."""
        return self._identity if self._identity is not None else self._digest()

    def freeze(self) -> "Forecaster":
        """A copy that computes the identity once and keeps it (itself if already frozen)."""
        if self._identity is not None:
            return self
        return dataclasses.replace(self, _identity=self._digest())

    def save(self, path: Path | str) -> None:
        """Model text + parameters + identity into one JSON file (atomic)."""
        path = Path(path)
        frozen = self.freeze()
        content = {"parameters": frozen.parameters, "identity": frozen.identity,
                   "model": frozen.model.model_to_string()}
        temp = path.with_suffix(path.suffix + ".writing")
        temp.write_text(json.dumps(content), encoding="utf-8")
        temp.replace(path)

    @classmethod
    def load(cls, path: Path | str) -> "Forecaster":
        """From `save`'s file; if the content identity does not match ValueError."""
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls(model=lgb.Booster(model_str=content["model"]), parameters=content["parameters"])
        if t.identity != content["identity"]:
            raise ValueError(f"{path}: the model content does not match the recorded identity")
        return t.freeze()


# ---------------------------------------------------------------------------
# Offline training (from the path's own history)
# ---------------------------------------------------------------------------


def train_offline(
    con, w, cell_map: CellMap, end=TRAINING_END, parameters: dict = PARAMETERS, validation_weeks: int = 8
) -> tuple[Forecaster, dict]:
    """A frozen `Forecaster` trained with the `[OFFLINE_START, end)` matrices of `con`'s
    tables (path 0: the published DuckDB; path p: the tables of that path's Lumoda
    run), and a summary.

    Summary: times (matrix, set, validation training, final training; s), row counts,
    validation deviance. Validation: the mean Poisson deviance, over the last
    `validation_weeks` training Mondays, of the model trained without them (their
    targets before `end`); for comparison the deviance of the `lag1` and `mean4`
    forecasts on the same rows. The final model is trained with every Monday."""
    t0 = time.perf_counter()
    end = pd.Timestamp(end).date()
    last = end - pd.Timedelta(days=1)
    key = source.cell_key(w)
    sales = source.daily_sales_matrix(con, key, OFFLINE_START, last)
    in_stock = source.daily_in_stock_matrix(con, key, OFFLINE_START, last)
    at = build_attributes(w, cell_map, OFFLINE_START)
    end_day = at.row(end)
    t1 = time.perf_counter()

    mondays = training_mondays(at, end_day)
    if len(mondays) <= validation_weeks:
        raise ValueError(f"{len(mondays)} training Mondays; not enough for validation")
    split = mondays[-validation_weeks]                       # the first validation Monday
    X, y = training_set(sales, in_stock, cell_map, at, end_day)
    X_d, y_d = training_set(sales, in_stock, cell_map, at, split + 7)    # the Mondays before the split
    n_d = len(y_d)
    t2 = time.perf_counter()

    model_d = Forecaster.fit(X_d, y_d, parameters)
    X_v, y_v = X.iloc[n_d:], y[n_d:]
    deviance = poisson_deviance(y_v, model_d.predict(X_v))
    t3 = time.perf_counter()

    forecaster = Forecaster.fit(X, y, parameters).freeze()
    t4 = time.perf_counter()
    summary = {
        "start": OFFLINE_START.isoformat(), "end": end.isoformat(),
        "mondays": len(mondays), "validation_mondays": validation_weeks,
        "rows": int(len(y)), "validation_rows": int(len(y_v)),
        "validation_deviance": deviance,
        "validation_deviance_lag1": poisson_deviance(y_v, X_v["lag1"].to_numpy()),
        "validation_deviance_mean4": poisson_deviance(y_v, X_v["mean4"].to_numpy()),
        "validation_mean_y": float(np.mean(y_v)),
        "validation_mean_prediction": float(model_d.predict(X_v).mean()),
        "matrix_seconds": round(t1 - t0, 1), "set_seconds": round(t2 - t1, 1),
        "validation_seconds": round(t3 - t2, 1), "training_seconds": round(t4 - t3, 1),
        "identity": forecaster.identity,
    }
    return forecaster, summary
