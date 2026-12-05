"""LightGBM (Poisson) store × option early-demand forecaster: the first 6 weeks' demand in each
store of a new option without history, from the option's public attributes, the store's
features and the store's past sales mix.

Rule: this module does not touch the hidden truth (`perakende_veri`), the engine
(`initial_allocation.engine`) or the referee; its input is `learning.learning_table` (the
seasons closed by the decision day) and the world's public `stores` table.

**Training.** The target is `demand` (early demand corrected for censoring, the definition of
the lookalike index); a row with `in_stock_days = 0` (demand NaN) is left out of training.
Every closed season of the table is used: the season type (`season_type`: SS or AW) is a
feature, there is no separate model. Objective Poisson, the target may be fractional
(corrected demand); thread count and seed fixed, `deterministic` on.

**Features** (`features`; the same function for training and forecast rows):

    option      category, subcategory, price_segment, fit, fabric, colour, pattern,
                gender (LightGBM categories); wave, list_price, initial_buy (numbers);
                season_type (category)
    store       store_type, store_region, store_city (categories); area_sqm, capacity (numbers)
    mix         share_subcategory, share_fit, share_price_segment: the share of the store's
                past early demand that falls on the option's subcategory / fit / price segment

**Mix and leakage.** `mix(table)` computes each store's demand shares (for subcategory, fit
and price segment separately) from the given learning table only. Taking a training row's
share straight from the whole table would mix the row's own target into its feature (at
forecast time the new option's demand is not in the past). So the training feature is K-fold
by option (`training_features`, K = `MIX_FOLDS`): the options are split into folds by a seeded
permutation, and a row's share is computed from the options outside its own fold. A forecast
row uses the mix of the whole table (`Forecaster.history_mix`). If the store has no history
(newly opened) the share is missing (NaN); if the store is known but the value was never seen,
0.

**Validation** (`validate`; `Forecaster.validation`): the mean Poisson deviance on a 20% set
held out by option (not by row), together with a store-mean baseline. Also the share deviance:
each option's forecast scaled to that option's true total demand (it measures only the quality
of the store shares; the absolute level for the coverage cap is in `deviance_model`).

**Identity** (`Forecaster.freeze`, `identity`): the SHA-256 of `booster.model_to_string()`, the
canonical JSON parameters and the content of the history mix; not the pickle bytes (the RPT
lesson on pickle identity: the run cache broke across processes). The policy puts this
identity into the run parameters.

**Canonical order** (this edition). LightGBM bins a categorical feature by its codes, and a
pandas categorical's codes follow its categories; the Turkish code takes the categories as the
sorted labels. The English labels sort differently, so every categorical here takes its
categories in the order of the Turkish labels (`_CATEGORY_KIND`: the shared keys
`retail_analytics.order` and the case's `ordering.LABELS`), which gives every row the Turkish
code. The store's mix total sums its value shares in the same order (`mix`), so the shares
are bit for bit the Turkish ones. The model text (and so the identity) carries the English
feature names and category lists; the model's numbers are the Turkish model's.

Ported from the Turkish `allocation/tahmin.py`.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from initial_allocation import ordering

OPTION_CATEGORICAL = ("category", "subcategory", "price_segment", "fit", "fabric", "colour", "pattern",
                      "gender")
OPTION_NUMERIC = ("wave", "list_price", "initial_buy")
MIX_FEATURES = ("subcategory", "fit", "price_segment")
SHARE_COLUMNS = [f"share_{c}" for c in MIX_FEATURES]
FEATURES = [
    *OPTION_CATEGORICAL, "season_type", *OPTION_NUMERIC,
    "store_type", "store_region", "store_city", "area_sqm", "capacity",
    *SHARE_COLUMNS,
]
CATEGORICAL = [*OPTION_CATEGORICAL, "season_type", "store_type", "store_region", "store_city"]
# The canonical kind each categorical takes its category order from (None: sorted as text,
# the same in both editions: SS / AW)
_CATEGORY_KIND = {
    "category": "category", "subcategory": "subcategory", "price_segment": "price_segment",
    "fit": "fit", "fabric": "fabric", "colour": "colour", "pattern": "pattern", "gender": "gender",
    "season_type": None, "store_type": "store_type", "store_region": "region", "store_city": "city",
}
# The mix features in the order of their Turkish names (alt_kategori, fiyat_segmenti, kalip):
# the row order of `mix`
_MIX_ORDER = ("subcategory", "price_segment", "fit")

MIX_FOLDS = 5            # the number of folds by option of the training mix
FOLD_SEED = 20261019
VALIDATION_SHARE = 0.20  # the share of options held out in validation
VALIDATION_SEED = 7
MIN_VALIDATION_OPTIONS = 5

DEFAULTS = {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 400, "min_child_samples": 20}
PARAMETER_KEYS = ("num_leaves", "learning_rate", "n_estimators", "min_child_samples")
_LGBM_FIXED = {
    "objective": "poisson",
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
    "verbosity": -1,
    "force_row_wise": True,
}


# ---------------------------------------------------------------------------
# Mix
# ---------------------------------------------------------------------------


def _usable(table: pd.DataFrame) -> pd.DataFrame:
    """The rows that may enter training and the mix: with in-stock days and a known demand; in
    (option, store) order, index 0..n-1. The canonical order is essential: floating-point sums
    (the mix shares) depend on the row order, and a difference in the last digit changes
    LightGBM's thresholds and so the `identity`."""
    t = table[(table["in_stock_days"] > 0).to_numpy() & table["demand"].notna().to_numpy()]
    return t.sort_values(["option", "store"], kind="stable", ignore_index=True)


def mix(table: pd.DataFrame) -> pd.DataFrame:
    """The subcategory / fit / price segment shares of a store's early demand.

    `table` is the learning table (only rows with in-stock days count; demand corrected for
    censoring). Returns the long form: `store, feature, value, share`; `share` is the share of
    the (feature, value) set in that store's total demand, summing to 1 per store and feature.
    If the store's total demand is 0 its share is NaN (no information).

    Order (this edition): the store's total runs over its values in the order of the Turkish
    labels, and the rows come in (store, feature, value) order with features and values in the
    order of their Turkish names, as the Turkish table."""
    t = _usable(table)
    parts = []
    for c in MIX_FEATURES:
        g = t.groupby(["store", c])["demand"].sum()
        # the per-store total sums the value groups in the Turkish label order (a float sum)
        g = ordering.sort_index(g, {"store": None, c: _CATEGORY_KIND[c]})
        total = g.groupby(level=0, sort=False).transform("sum")
        share = (g / total.where(total > 0)).rename("share").reset_index().rename(columns={c: "value"})
        share.insert(1, "feature", c)
        parts.append(share)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["store", "feature", "value", "share"])
    df["store"] = df["store"].astype(np.int64)
    df["value"] = df["value"].astype(str)
    return _mix_order(df)[["store", "feature", "value", "share"]]


def _mix_order(df: pd.DataFrame) -> pd.DataFrame:
    """`df` in (store, feature, value) order, features and values in the order of their
    Turkish names (the Turkish `sort_values(["magaza", "ozellik", "deger"])`); index 0..n-1."""
    feature_rank = df["feature"].map({f: i for i, f in enumerate(_MIX_ORDER)}).to_numpy()
    value_rank = np.zeros(len(df), dtype=np.int64)
    for f in _MIX_ORDER:
        m = (df["feature"] == f).to_numpy()
        if m.any():
            value_rank[m] = ordering.rank(_CATEGORY_KIND[f], df.loc[m, "value"])
    p = np.lexsort((value_rank, feature_rank, df["store"].to_numpy()))
    return df.iloc[p].reset_index(drop=True)


def _shares(rows: pd.DataFrame, history_mix: pd.DataFrame) -> pd.DataFrame:
    """The rows' (store, feature value) shares: `SHARE_COLUMNS`, in the rows' order."""
    known = set(history_mix.loc[history_mix["share"].notna(), "store"].tolist())
    store = rows["store"].to_numpy().astype(np.int64)
    is_known = np.fromiter((m in known for m in store), dtype=bool, count=len(store))
    out = {}
    for c, name in zip(MIX_FEATURES, SHARE_COLUMNS):
        k = history_mix[history_mix["feature"] == c].set_index(["store", "value"])["share"]
        key = pd.MultiIndex.from_arrays([store, rows[c].astype(str).to_numpy()])
        share = k.reindex(key).to_numpy(dtype=np.float64)
        out[name] = np.where(is_known & np.isnan(share), 0.0, share)
    return pd.DataFrame(out, index=rows.index)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def _category(column: str, values) -> pd.Categorical:
    """A categorical whose categories come in the order of the Turkish labels (module note)."""
    return ordering.categorical(_CATEGORY_KIND[column], values)


def features(table: pd.DataFrame, stores: pd.DataFrame, history_mix: pd.DataFrame) -> pd.DataFrame:
    """Per-row features (`FEATURES`, with `table`'s index). The same for training and forecast.

    table        `store` (store index: the row position in `stores`) and option attribute
                 (`learning.ATTRIBUTES`, `initial_buy`) columns; no demand needed
    stores       the world's `stores` table (`type, region, city, area_sqm, capacity`)
    history_mix  `mix(...)`; for a training row `training_features` folds by option

    Categoricals have the `category` dtype (the category list from the call's values, in the
    order of the Turkish labels; at forecast time LightGBM maps them to the training list, an
    unseen value counts as missing)."""
    idx = table["store"].to_numpy().astype(np.int64)
    if len(idx) and (idx.min() < 0 or idx.max() >= len(stores)):
        raise ValueError(f"store index outside 0..{len(stores) - 1}")
    df = pd.DataFrame(index=table.index)
    for c in OPTION_CATEGORICAL:
        df[c] = _category(c, table[c])
    df["season_type"] = _category("season_type", table["season_code"].astype(str).str[:2])
    for c in OPTION_NUMERIC:
        df[c] = table[c].to_numpy(dtype=np.float64)
    for c in ("type", "region", "city"):
        df[f"store_{c}"] = _category(f"store_{c}", stores[c].to_numpy()[idx])
    for c in ("area_sqm", "capacity"):
        df[c] = stores[c].to_numpy(dtype=np.float64)[idx]
    df[SHARE_COLUMNS] = _shares(table, history_mix)
    return df[FEATURES]


def option_folds(options: np.ndarray, folds: int = MIX_FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """option index -> fold (0..folds-1): a seeded permutation, balanced folds (at most one apart)."""
    u = np.unique(np.asarray(options, dtype=np.int64))
    folds = min(folds, len(u))
    order = np.random.default_rng(seed).permutation(len(u))
    k = np.empty(len(u), dtype=np.int64)
    k[order] = np.arange(len(u)) % folds
    return pd.Series(k, index=u)


def training_features(table: pd.DataFrame, stores: pd.DataFrame,
                      folds: int = MIX_FOLDS) -> tuple[pd.DataFrame, np.ndarray]:
    """(X, y): the features and target (`demand`) of the rows that may enter training (with
    in-stock days).

    The mix features are folded by option (module note): a row's share is computed from the
    rows outside its own fold's options. The row order is `table`'s (the usable rows)."""
    t = _usable(table)
    if len(t) == 0:
        return features(t, stores, mix(t)), np.zeros(0)
    fold = t["option"].map(option_folds(t["option"].to_numpy(), folds)).to_numpy()
    X = features(t, stores, mix(t.iloc[:0]))      # the mix columns are filled below fold by fold
    share = np.full((len(t), len(SHARE_COLUMNS)), np.nan)
    for k in np.unique(fold):
        inside = fold == k
        share[inside] = _shares(t[inside], mix(t[~inside])).to_numpy()
    X[SHARE_COLUMNS] = share
    return X, t["demand"].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def poisson_deviance(y: np.ndarray, forecast: np.ndarray) -> float:
    """Mean Poisson deviance; the forecast is clipped below at 1e-6."""
    y = np.asarray(y, dtype=float)
    t = np.clip(np.asarray(forecast, dtype=float), 1e-6, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / t) - (y - t), t)
    return float(2.0 * term.mean())


def _canonical(parameters: dict) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


def _train_model(table: pd.DataFrame, stores: pd.DataFrame,
                 parameters: dict) -> tuple[lgb.Booster, pd.DataFrame]:
    """(Booster, the table's history mix); ValueError if the table is empty or its target is
    zero, or if the parameter keys differ from `PARAMETER_KEYS`."""
    if set(parameters) != set(PARAMETER_KEYS):
        raise ValueError(f"the parameter keys must be {sorted(PARAMETER_KEYS)}: {sorted(parameters)}")
    X, y = training_features(table, stores)
    if len(y) == 0 or y.sum() <= 0:
        raise ValueError("the training target is empty or all zero")
    p = {k: parameters[k] for k in PARAMETER_KEYS if k != "n_estimators"}
    data = lgb.Dataset(X, label=y, categorical_feature=CATEGORICAL, free_raw_data=True)
    model = lgb.train({**p, **_LGBM_FIXED}, data, num_boost_round=int(parameters["n_estimators"]))
    return model, mix(table)


def _predict(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    t = np.asarray(model.predict(X), dtype=float)
    return np.clip(np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)


def validate(table: pd.DataFrame, stores: pd.DataFrame, parameters: dict = DEFAULTS,
             excluded: np.ndarray | None = None) -> dict:
    """Validation by option: the `excluded` options (else a seeded 20%) are held out of
    training, and the model trained on the rest is tested on the held-out rows. `{}` if there
    are too few options.

    The deviances are mean Poisson deviances (lower is better):
      deviance_model / deviance_base   against a store-mean baseline (base: the store's mean
                                       demand in the training set; the overall mean without
                                       the store)
      deviance_share_model / _base     each held-out option's forecast scaled to that
                                       option's true total (store shares only)
    plus the row / option counts and the mean target / forecast."""
    t = _usable(table)
    options = np.unique(t["option"].to_numpy())
    if excluded is None:
        n = int(round(VALIDATION_SHARE * len(options)))
        out = np.random.default_rng(VALIDATION_SEED).permutation(options)[:n]
    else:
        out = np.intersect1d(np.asarray(excluded, dtype=np.int64), options)
    held = np.isin(t["option"].to_numpy(), out)
    if len(out) < 1 or len(options) - len(out) < MIN_VALIDATION_OPTIONS:
        return {}
    training, test = t[~held], t[held]
    model, history = _train_model(training, stores, parameters)
    y = test["demand"].to_numpy(dtype=np.float64)
    forecast = _predict(model, features(test, stores, history))

    mean = training.groupby("store")["demand"].mean()
    base = test["store"].map(mean).fillna(training["demand"].mean()).to_numpy(dtype=np.float64)

    def share_scaled(proposal: np.ndarray) -> np.ndarray:
        o = test["option"].to_numpy()
        true = pd.Series(y).groupby(o).transform("sum").to_numpy()
        total = pd.Series(proposal).groupby(o).transform("sum").to_numpy()
        return np.where(total > 0, proposal * true / np.where(total > 0, total, 1.0), 0.0)

    return {
        "n_training": int(len(training)), "n_validation": int(len(test)),
        "n_training_options": int(len(options) - len(out)), "n_validation_options": int(len(out)),
        "deviance_model": poisson_deviance(y, forecast), "deviance_base": poisson_deviance(y, base),
        "deviance_share_model": poisson_deviance(y, share_scaled(forecast)),
        "deviance_share_base": poisson_deviance(y, share_scaled(base)),
        "mean_target": float(y.mean()), "mean_prediction": float(forecast.mean()),
    }


@dataclass(frozen=True, eq=False)
class Forecaster:
    """The trained model, its parameters and the training table's history mix. `identity` from
    content.

    history_mix  the `mix` of the whole training table: given to the forecast rows' `features`
    validation   the summary of `validate` (`{}`: not enough options to validate)"""

    model: lgb.Booster
    parameters: dict
    history_mix: pd.DataFrame
    validation: dict
    _identity: str | None = None

    @classmethod
    def train(cls, table: pd.DataFrame, stores: pd.DataFrame,
              parameters: dict = DEFAULTS) -> "Forecaster":
        """`table` the learning table (seasons closed by the decision day); a row with
        `in_stock_days = 0` stays out of training. ValueError if the target is empty or all zero
        (Poisson refuses it)."""
        model, history = _train_model(table, stores, parameters)
        return cls(model=model, parameters=dict(parameters), history_mix=history,
                   validation=validate(table, stores, parameters))

    def predict(self, feature_rows: pd.DataFrame) -> np.ndarray:
        """Units: float[len] >= 0, finite. The columns must be `FEATURES` (the output of
        `features`)."""
        if list(feature_rows.columns) != FEATURES:
            raise ValueError(f"the columns must be FEATURES: {list(feature_rows.columns)}")
        return _predict(self.model, feature_rows)

    def _digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.model.model_to_string().encode("utf-8"))
        h.update(b"\0")
        h.update(_canonical(self.parameters).encode("utf-8"))
        h.update(b"\0")
        k = self.history_mix
        h.update(k[["store", "feature", "value"]].to_csv(index=False).encode("utf-8"))
        h.update(np.round(k["share"].to_numpy(dtype=np.float64), 12).tobytes())
        return h.hexdigest()

    @property
    def identity(self) -> str:
        """Content digest (SHA-256 hex): the kept one if frozen, computed otherwise."""
        return self._identity if self._identity is not None else self._digest()

    def freeze(self) -> "Forecaster":
        """A copy that computes the identity once and keeps it (itself if already frozen)."""
        if self._identity is not None:
            return self
        return dataclasses.replace(self, _identity=self._digest())
