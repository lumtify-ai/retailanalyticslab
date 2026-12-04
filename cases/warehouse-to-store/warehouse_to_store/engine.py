"""The generator's only door: the v4 world, policy injection, recorders, the run cache,
the hidden truth — and the relabelling of all of it into English.

A copy of the RPT case's `repeat_order/engine.py` (Ruling R1: not moved into a shared
part; RPT's code digest and grid are kept). Differences: the initial buy ratio (world and
key), the recorder wrappers, only replenishment is injected, no RPT-specific
`policy_view`.

In the case only this module imports `perakende_veri` (the v4 generator, installed
pinned from the Turkish repository) and `retail_lab_data` (the glossary that relabels its
output). The decision modules (`source`, `ledger`, `need`, `allocation`, `forecast`,
`snapshot`, `policy`, `calibration`, `story`) do not import this module either
(`tests/test_leak.py` locks it); a policy reads only the `View` and the world's public
fields. The hidden truth (`Run.truth`) goes only to measurement and the report.

    w = world()                                       # the FULL v4 world, in English (in-process cache)
    w = world("full", initial_buy_ratio=0.7)          # AW25 initial buy at 0.7 of plan
    k = run(my_arm, name="rule", parameters={...})
    k.tables["sales"], k.truth, k.logs["initial_allocation"], k.meta

THE BOUNDARY. The generator speaks Turkish: its world, its view of a decision morning
and its tables carry Turkish names, ids and labels. This module translates all of
them through the glossary (`glossary/columns.tsv`, `values.tsv`, `value_columns.tsv`,
`codes.tsv`, `names.tsv`, `hidden.tsv`) before anything else sees them:

    World     the public face of the generator's world (stores, products, options,
              packs, suppliers, promotions, seasons, calendar, plans, the cell arrays) under
              English names (`World`; the names the glossary has no row for — the
              engine's own fields — are in `WORLD_FIELDS`, `OPTION_FIELDS`,
              `CALENDAR_FIELDS`, recorded in `glossary/library.tsv`, kind `rpt_engine`)
    View      the decision morning the engine shows a policy (`View`: `VIEW_FIELDS`,
              open orders with `ORDER_FIELDS` and `ORDER_KINDS`)
    Transfers the outlet transfer requests of Lumoda's `outlet_transfer` rule
              (`TRANSFER_FIELDS`; the generator's `Transferler`)
    tables    the 18 published tables of a run and its hidden truth, relabelled
              (`_english_frame`; a categorical keeps its codes and its category order,
              a translated id keeps its rank: the Turkish categories are sorted, so the
              English ones come in canonical order)

An injected English policy is wrapped (`_Hook`): the engine calls the wrapper with its
Turkish view (and the hook's other arguments), the wrapper gives the policy the English
view. Lumoda's own rules (`lumoda(...)`) are wrapped the other way (`_Native`): an
English policy calls them with the English view, they get the engine's view. Policies
return indexes and arrays: numbers, no names; the one structured output, `Transfers`,
crosses the boundary field by field (the same arrays).

RUN. `run` runs `simulate(..., record_demand=True, demand_seed, operations_seed)` with
`Politikalar(replenishment=..., ilk_dagitim=..., outlet_akisi=...)` (a field not given is
Lumoda's) and returns:

    tables    the CLEAN form of the 18 published tables (`hareket_tablolari`: same
              schema, same window, no dirty records). Not dirtied, so that the
              differences between arms come from decisions only; the published form
              is `published_form(tables)` (the same dirty records).
    truth     cell-day hidden truth (`truth_table`; the referee's definition)
    logs      the recorders' (`initial_allocation`, `outlet_transfer`) and the injected
              policy's `log_table()` DataFrames (if any): a run read from the cache does
              not run the policy, its side effect comes from here
    meta      the key's components, time, peak memory, row counts

RECORDERS. With `record=True` (the default) Lumoda's two non-policy decisions,
`initial_allocation(view, o)` and `outlet_transfer(view, os)`, are injected wrapped in a
`Recorder`: it calls what it wraps unchanged, returns the same object and appends every
call to its live `log` list as `{"day", "args", "output"}` (a copy of the output; Ruling
R3). It does not change the output (`test_recorder_does_not_change_output`, the
equivalence test). The shadow ledger (spec §3.4) reads the DC's gross flows from these
logs: `run` gives the same recorder objects to the replenishment policy with
`policy.attach({"initial_allocation": r1, "outlet_transfer": r2})` (if it has the method;
not called with `record=False`). A log is the policy's decision, not what the engine
applied: the engine clips the initial allocation with the candidate mask and the DC
stock, and may defer the dispatch to the day before launch (the log's `day` is the
decision day). These inner recorders always wrap Lumoda, so only the `record` flag
enters the key. A policy the case wraps itself (Ruling R4:
`run(Recorder(lumoda("replenishment")), ...)`) carries what it wraps into the key through
`base`.

`run(..., lazy=True)` (needs the cache) returns a `RunRecord` without loading the
tables: tables and hidden truth are read from disk on demand, only the needed columns
and SKUs (`table(name, columns, products)`; the same method on `Run`).

CACHE. In the `cache` folder (default `output/runs/`) one subfolder per run,
`<name>_<key[:20]>`: tables, logs and hidden truth as Parquet, `meta.json` last. The
folder is first written as `.writing-…`, then put in place with a single `os.replace`; a
folder without `meta.json` or with a key that does not match is not read; a record
whose meta is complete but whose Parquet is missing / broken is deleted and run again;
`.writing-*` leftovers older than this process are deleted. The key (`cache_key`):
`name`, `parameters` (canonical JSON), the initial buy ratio, the `record` flag, the
policy type (class / function full name) and identity, the two seeds, the scale, the
number of days, the code digest (only the sources that affect the run: `RUN_MODULES`,
their shared-package closure, `perakende_veri/v4/**/*.py`, the glossary files and module
that relabel the output; line ends LF), the fingerprint of the v4 DuckDB file (name,
size, mtime), the numpy / pandas / pyarrow / lightgbm / scikit-learn versions.

HISTORY RECORD. If the policy carries `needs_history = True` (the in-engine
decision-time estimator) the engine runs with `gecmis_kaydi=True`. The record only reads,
the outputs are identical; it does not enter the key.

LUMODA. The decision modules do not import the generator, so Lumoda's current rules are
given to the arms as arguments: `lumoda("replenishment")` (v4 `lumoda_replenishment`).

THE POLICY'S OWN IDENTITY. If the injected policy has a `parameters()` method its output,
and if it has a `base` (the policy it wraps; e.g. an arm's Lumoda rule, the policy a
recorder wraps) that one's type and identity (recursively), enter the key by themselves
(`policy_identity`). Learnt objects carry their identity FROM CONTENT (spec §3.3; the
RPT lesson on pickle identity): a content digest through `freeze()`; a LightGBM model's
digest is the SHA-256 of `booster.model_to_string()` (not the pickle bytes).

**Policies are Python objects; the key knows them by `name` + `parameters` + identity.**
The caller must put EVERY parameter that changes a policy's behaviour (cap, pack rule,
priority, the key of the run the training data came from, …) into `parameters` or into
the policy's `parameters()`; otherwise two policies that behave differently read the
same cache record. A measurement's result (game / paths / calibration) enters a policy
only through `parameters`. A code change is caught by the digest, a data change by the
fingerprint. The code digest is taken from the files at call time: code changed while
the process is open (the loaded module is old) is not caught; restart the process.

Runs are sequential: the cache is not protected against concurrent writes. A FULL run
~4–7 min, peak ~10 GB. `world` keeps one world per (scale, ratio) (in-process); in a long
process with several ratios `world.cache_clear()` frees the memory.
"""

import ast
import copy
import dataclasses
import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import sys
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import perakende_veri.v4 as _v4_package
import retail_lab_data.glossary as _glossary_module
from perakende_veri.v4 import sabitler as _v4_constants
from perakende_veri.v4 import tablolar as _v4_tables
from perakende_veri.v4.dunya import akislar as _v4_streams
from perakende_veri.v4.dunya import dunya_kur as _v4_build_world
from perakende_veri.v4.kirlet import kirlet as _v4_dirty
from perakende_veri.v4.magaza import Olcek as _V4Scale
from perakende_veri.v4.motor import simule_et as _v4_simulate
from perakende_veri.v4.politika import Politikalar as _V4Policies
from perakende_veri.v4.politika import Transferler as _V4Transfers
from perakende_veri.v4.politika import lumoda_politikalari as _v4_lumoda_policies
from retail_analytics import source as shared

_G = _glossary_module.load()

SEED = _v4_constants.TOHUM
PACKAGE_NAME = "warehouse_to_store"
PACKAGE_ROOT = Path(__file__).resolve().parent                    # cases/warehouse-to-store/warehouse_to_store
RUN_DIR = PACKAGE_ROOT.parent / "output" / "runs"
DATA_PATH = shared.DEFAULT_PATH
SCALES = {"full": _V4Scale.TAM, "small": _V4Scale.KUCUK}

# Sources that enter the code digest (only those that affect a run):
#   warehouse_to_store  RUN_MODULES (a file that does not exist yet is skipped).
#          Measurement, narrative and calibration (RUN_EXCLUDED; the case root's
#          report*.py, scenarios.py, tests) do not change a run: if a measurement's result
#          enters a policy (e.g. the safety stock the calibration chose, Ruling R5) that
#          result enters `parameters`. Every module of warehouse_to_store/ is in one of
#          the two lists (tests/test_engine.py). `ordering` is new in this edition (the
#          canonical sort keys the run modules use).
#   shared SHARED_SEED in retail_analytics + the import closure of the shared modules
#          the case sources import (AST; unreachable modules such as the referee do not
#          enter)
#   v4     perakende_veri/v4/**/*.py
#   glossary  the glossary files and module that relabel the engine's output
RUN_MODULES = (
    "engine", "constants", "source", "ledger", "need", "allocation", "forecast", "snapshot",
    "policy", "ordering",
)
RUN_EXCLUDED = ("metrics", "game", "paths", "story", "scenarios", "calibration")
SHARED_SEED = ("source", "stock", "features", "multipliers", "demand", "prepare")
SHARED_PACKAGE = "retail_analytics"
GLOSSARY_FILES = ("columns.tsv", "values.tsv", "value_columns.tsv", "codes.tsv", "names.tsv",
                  "hidden.tsv")
CODE_ROOTS = {
    PACKAGE_NAME: PACKAGE_ROOT,
    "shared": Path(shared.__file__).resolve().parent,              # retail_analytics/
    "v4": Path(_v4_package.__file__).resolve().parent,
    "glossary": Path(_glossary_module.GLOSSARY_DIR),
}

_HIDDEN = {r["name_tr"]: r["name_en"] for r in _G.rows("hidden.tsv")}
# The generator's names of its raw outputs and of the hidden-truth split (Turkish, as
# the generator and the referee's definition speak)
_RAW_DEMAND, _RAW_SALES, _RAW_SUBSTITUTE, _RAW_HIDDEN_LOSS = "talep", "satis", "ikame_satis", "gizli_kayip"
_TRUTH_TR = ("talep", "kendi_satis", "karsilanmayan", "ikameye_giden", "kalici_kayip")
TRUTH_COLUMNS = tuple(_HIDDEN[c] for c in _TRUTH_TR)
TRUTH = "truth"
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# With `record=True` Lumoda's non-policy decisions wrapped in recorders (HOOKS names)
RECORDED = ("initial_allocation", "outlet_transfer")

# The engine's own field names (no published table carries them; recorded in
# glossary/library.tsv, kind `rpt_engine`, and checked by tests/test_engine.py)
WORLD_FIELDS = {
    "hucre_magaza": "cell_store", "hucre_sku": "cell_sku", "hucre_option": "cell_option",
    "hucre_online": "cell_online", "hucre_acilis": "cell_open", "hucre_kapanis": "cell_close",
    "hucre_outlet_akisi": "cell_outlet_transfer", "sku_option": "sku_option",
    "sku_beden_payi": "sku_size_share", "ilk_alim": "initial_buy", "sapma_rpt": "rpt_deviation",
    "tohum": "seed", "gun_sayisi": "n_days",
}
OPTION_FIELDS = {"sezonluk": "seasonal", "lansman_gun": "launch_day", "indirim_gun": "markdown_day",
                 "cikis_gun": "exit_day"}
CALENDAR_FIELDS = {"pazartesi_mi": "is_monday", "black_friday_mi": "is_black_friday"}
VIEW_FIELDS = {
    "gun": "day", "tarih": "date", "magaza_stok": "store_stock", "depo": "dc_stock",
    "yolda": "in_transit", "satis_gecmisi": "sales_history", "stoklu_gecmisi": "in_stock_history",
    "satis_28": "sales_28", "gonderilen_option": "shipped_option", "satilan_option": "sold_option",
    "satilan_option_magaza": "sold_option_store", "rpt_sayisi": "rpt_count",
    "ilk_dagitim_gun": "initial_allocation_day", "fiyat_orani": "price_rate",
    "acik_magaza": "store_open", "kapanacak": "closing_decided", "operasyon_tohumu": "operations_seed",
    "satis_oncesi_gecmisi": "before_sales_history", "fiyat_gecmisi": "price_history",
    "stok_fotograflari": "stock_snapshots",
}
ORDER_FIELDS = {"tip": "kind", "option": "option", "siparis_gun": "order_day",
                "planlanan_gun": "planned_day", "skular": "skus", "adetler": "units",
                "tedarikci": "supplier"}
# The kinds of an engine order: the published order types, plus the opening stock
# orders of day 0 (`baslangic`, never published)
ORDER_KINDS = {**_G.domains["order_type"], "baslangic": "opening_stock"}
# The engine's policy hooks (the `Politikalar` field names)
HOOKS = {"initial_allocation": "ilk_dagitim", "pack_choice": "paket_secimi",
         "replenishment": "replenishment", "rpt": "rpt", "markdown": "markdown",
         "opening": "acilis", "closing": "kapanis", "manual_transfer": "elle_transfer",
         "outlet_transfer": "outlet_akisi"}
# The fields of an outlet transfer request (the generator's `Transferler`; recorded in
# glossary/library.tsv, kind `wts_engine`)
TRANSFER_FIELDS = {"kaynak": "source", "hedef": "destination", "sku": "sku", "adet": "units"}


# ---------------------------------------------------------------------------
# Relabelling (Turkish generator output → English)
# ---------------------------------------------------------------------------


def _translate(table_tr: str, column_tr: str, s: pd.Series) -> pd.Series:
    """The English values of a Turkish string column (`Glossary.value`). A categorical
    keeps its codes and its category order; other columns map each distinct value."""
    def f(v):
        return _G.value(table_tr, column_tr, v)

    if isinstance(s.dtype, pd.CategoricalDtype):
        return s.cat.rename_categories([f(v) for v in s.cat.categories])
    values = s.to_numpy(dtype=object)
    known = {v: f(v) for v in pd.unique(values) if v is not None and v == v}
    return pd.Series([known.get(v, v) if v is not None and v == v else v for v in values],
                     index=s.index, dtype=s.dtype, name=s.name)


def _english_frame(table_tr: str, df: pd.DataFrame, extra: dict | None = None) -> pd.DataFrame:
    """A Turkish generator table under its English column names with English values.
    `extra`: the engine's own column names (not in the glossary's published tables).
    Rows keep their order and index."""
    extra = extra or {}
    out = {}
    for c in df.columns:
        if c in extra:
            out[extra[c]] = df[c]
            continue
        en = _G.column(table_tr, c)
        out[en] = _translate(table_tr, c, df[c]) if (table_tr, c) in _G.value_columns else df[c]
    return pd.DataFrame(out, index=df.index)


def _english_tables(tables: dict) -> dict:
    return {_G.table(name): _english_frame(name, df) for name, df in tables.items()}


_TABLE_TR = {v: k for k, v in _G.tables.items()}


def _turkish_frame(table_en: str, df: pd.DataFrame, world: "World") -> pd.DataFrame:
    """The inverse of `_english_frame` for a run table (the generator's dirtying step
    needs its own names): column names back, categorical labels back through the
    inverse of the forward map over the world's universe of that column."""
    table_tr = _TABLE_TR[table_en]
    names = {en: tr for (t, tr), en in _G.columns.items() if t == table_tr}
    out = {}
    for c in df.columns:
        tr = names[c]
        s = df[c]
        if (table_tr, tr) in _G.value_columns:
            inverse = {_G.value(table_tr, tr, v): v for v in world._universe(table_tr, tr)}

            def back(v, _inv=inverse, _c=c):
                if v not in _inv:
                    raise _glossary_module.MissingEnglish(f"no Turkish value for {table_en}.{_c} {v!r}")
                return _inv[v]

            if isinstance(s.dtype, pd.CategoricalDtype):
                s = s.cat.rename_categories([back(v) for v in s.cat.categories])
            else:
                vals = s.to_numpy(dtype=object)
                s = pd.Series([back(v) if v is not None and v == v else v for v in vals],
                              index=s.index, dtype=s.dtype, name=s.name)
        out[tr] = s
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# The world and what the policy sees
# ---------------------------------------------------------------------------


class World:
    """The public face of the generator's world, in English (see the module note).

    Frames: `stores`, `store_events`, `products`, `options` (+ `OPTION_FIELDS`),
    `packs`, `suppliers`, `promotions`, `seasons`, `calendar` (+ `CALENDAR_FIELDS`),
    `plan_tables`. Arrays and methods: `WORLD_FIELDS`, `forward_plan(day, days)`,
    `forward_plan_option(day, days)`, `plan_daily` ([day, channel, option]).
    `rpt_deviation` is the world's hidden truth (the realised RPT delivery deviation): no
    module of this case reads it (`tests/test_leak.py`)."""

    def __init__(self, native):
        self.native = native
        w = native
        self.stores = _english_frame("magaza", w.magazalar)
        self.store_events = _english_frame("magaza_olay", w.magaza_olay)
        self.products = _english_frame("urun", w.urunler)
        self.options = _english_frame("urun", w.optionlar, OPTION_FIELDS)
        self.packs = _english_frame("paket", w.paketler)
        self.suppliers = _english_frame("tedarikci", w.tedarikciler)
        self.promotions = _english_frame("kampanya", w.kampanya)
        self.seasons = _english_frame("sezon", w.sezon)
        self.calendar = _english_frame("takvim", w.takvim, CALENDAR_FIELDS)
        self.plan_tables = {_G.table(k): _english_frame(k, v) for k, v in w.plan_tablolari.items()}
        for tr, en in WORLD_FIELDS.items():
            setattr(self, en, getattr(w, tr))
        self.plan_daily = w.plan_ozeti.gunluk

    def forward_plan(self, day: int, days: int) -> np.ndarray:
        return self.native.ileri_plan(day, days)

    def forward_plan_option(self, day: int, days: int) -> np.ndarray:
        return self.native.ileri_plan_option(day, days)

    def _universe(self, table_tr: str, column_tr: str) -> list:
        """The Turkish values a string column of a run table can take (for
        `_turkish_frame`)."""
        form, domain = _G.value_columns[table_tr, column_tr]
        w = self.native
        if form == _glossary_module.ID:
            stores = list(w.magazalar["magaza_id"].astype(str))
            words = [tr for (part, tr), _ in _G.codes["location"].items() if part == "word"]
            ids = {"store_id": stores, "location": stores + words,
                   "product_id": list(w.urunler["urun_id"].astype(str)),
                   "promotion_id": list(w.kampanya["kampanya_id"].astype(str)),
                   "pack_id": list(w.paketler["paket_id"].astype(str))}
            return ids[domain]
        return list(_G.domains[domain])


def _ratio(initial_buy_ratio) -> float:
    r = float(initial_buy_ratio)
    if not (np.isfinite(r) and r > 0):
        raise ValueError(f"the initial buy ratio must be finite and > 0: {initial_buy_ratio!r}")
    return r


@functools.lru_cache(maxsize=None)
def _world(scale: str, initial_buy_ratio: float) -> World:
    return World(_v4_build_world(SCALES[scale], ilk_alim_orani=initial_buy_ratio))


def world(scale: str = "full", initial_buy_ratio: float = 1.0) -> World:
    """The v4 world in English (`dunya_kur`, the default seed; in-process cache, FULL
    ~20 s). `initial_buy_ratio` lowers the initial buy of AW25's seasonal options to this
    fraction of plan (1.0 is the published world); the ratio is in the cache key."""
    if scale not in SCALES:
        raise ValueError(f"the scale must be one of {sorted(SCALES)}: {scale!r}")
    return _world(scale, _ratio(initial_buy_ratio))


world.cache_clear = _world.cache_clear


@dataclass(frozen=True)
class Transfers:
    """Goods movement requests, per row: `source` → `destination` (store row index; −1 =
    the DC), `sku`, `units` (the generator's `Transferler`, field by field)."""

    source: np.ndarray
    destination: np.ndarray
    sku: np.ndarray
    units: np.ndarray


_TRANSFER_TR = {en: tr for tr, en in TRANSFER_FIELDS.items()}


def _to_english(out):
    """A native output an English policy sees: `Transferler` → `Transfers` (the same
    arrays); anything else unchanged."""
    if isinstance(out, _V4Transfers):
        return Transfers(**{TRANSFER_FIELDS[f.name]: getattr(out, f.name) for f in dataclasses.fields(out)})
    return out


def _to_native(out):
    """The inverse of `_to_english` for what a hook returns to the engine."""
    if isinstance(out, Transfers):
        return _V4Transfers(**{_TRANSFER_TR[f.name]: getattr(out, f.name) for f in dataclasses.fields(out)})
    return out


class _Native:
    """One of Lumoda's own rules, callable with the English view (and the hook's other
    arguments)."""

    def __init__(self, policy):
        self.native = policy

    def __call__(self, view, *args):
        return _to_english(self.native(view.raw, *args))


def lumoda(name: str):
    """Lumoda's v4 policy, callable with the English view (`HOOKS` names:
    "replenishment", "initial_allocation", …)."""
    p = _v4_lumoda_policies()
    if name not in HOOKS:
        raise ValueError(f"Lumoda's policy must be one of {sorted(HOOKS)}: {name!r}")
    return _Native(p[HOOKS[name]])


def _copy(x):
    """The copy that enters the log: a numpy scalar to a Python number, the rest a deep
    copy."""
    if isinstance(x, np.generic):
        return x.item()
    return copy.deepcopy(x)


def _scalar(x) -> bool:
    return isinstance(x, (bool, int, float, np.generic))


class Recorder:
    """Wraps a policy: calls it unchanged, returns the same object, logs every call (does
    not change the output).

    `log` (a live list; Ruling R3): for every call `{"day": view.day, "args": (copies of
    the arguments other than the view), "output": a copy of the output}`. Examples:
    `initial_allocation` → `args=(o,)`, `output` [M] packs; `outlet_transfer` →
    `args=(os,)`, `output` `Transfers`; `replenishment` → `args=()`, `output` [C] request.
    A copy: the log does not change even if the engine or the policy changes the returned
    object later.

    `base` is the wrapped policy: `policy_identity` carries its type and identity into the
    key (the recorder is a shell without an identity). `needs_history` and `attach` pass
    through to the wrapped policy. It shadows the wrapped policy's own `log_table`.
    """

    def __init__(self, base):
        self.base = base
        self.log: list[dict] = []

    def __call__(self, view, *args):
        out = self.base(view, *args)
        self.log.append({"day": int(view.day), "args": tuple(_copy(a) for a in args),
                         "output": _copy(out)})
        return out

    @property
    def needs_history(self) -> bool:
        return bool(getattr(self.base, "needs_history", False))

    def attach(self, recorders: dict) -> None:
        f = getattr(self.base, "attach", None)
        if callable(f):
            f(recorders)

    def log_table(self) -> pd.DataFrame:
        """Long form (int64): `day`, the scalar arguments (`arg0`, `arg1`, …; an array
        argument, e.g. the outlet transfer's `os`, is not in the table), then the non-zero
        rows of the output:

            1-D array                     `index`, `value` (the non-zero elements)
                                          (initial allocation: index = store, value =
                                          packs; replenishment: index = cell, value =
                                          requested units)
            dataclass of arrays           the field names (`Transfers`: `source,
                                          destination, sku, units`), one row per row

        Without a log an empty table with only `day`."""
        parts = []
        for e in self.log:
            scalars = {f"arg{i}": a for i, a in enumerate(e["args"]) if _scalar(a)}
            c = e["output"]
            if isinstance(c, np.ndarray) and c.ndim == 1:
                i = np.flatnonzero(c)
                columns = {"index": i, "value": c[i]}
            elif dataclasses.is_dataclass(c) and not isinstance(c, type):
                columns = {f.name: np.asarray(getattr(c, f.name)) for f in dataclasses.fields(c)}
            else:
                raise TypeError(f"an output type that does not go into the log table: {type(c).__name__}")
            n = len(next(iter(columns.values()))) if columns else 0
            parts.append(pd.DataFrame(
                {"day": np.full(n, e["day"]), **{a: np.full(n, v) for a, v in scalars.items()},
                 **columns}))
        if not parts:
            return pd.DataFrame({"day": np.zeros(0, dtype=np.int64)})
        df = pd.concat(parts, ignore_index=True)
        return df.astype({c: np.int64 for c in df.columns if pd.api.types.is_integer_dtype(df[c])})


class View:
    """The engine's decision morning in English (`VIEW_FIELDS`; `open_orders` with
    `ORDER_FIELDS`, `kind` in `ORDER_KINDS`). `raw` is the engine's own view: only
    `_Native` passes it on."""

    def __init__(self, raw, world_: World):
        self.raw = raw
        self.world = world_
        self._open = None

    def __getattr__(self, name):
        if name in _VIEW_TR:
            return getattr(self.raw, _VIEW_TR[name])
        raise AttributeError(name)

    @property
    def open_orders(self) -> tuple:
        if self._open is None:
            orders = []
            for s in self.raw.acik_siparisler:
                unknown = set(s) - set(ORDER_FIELDS)
                if unknown:
                    raise _glossary_module.MissingEnglish(f"engine order fields without English: {unknown}")
                d = {ORDER_FIELDS[k]: v for k, v in s.items()}
                d["kind"] = ORDER_KINDS[d["kind"]]
                orders.append(d)
            self._open = tuple(orders)
        return self._open


_VIEW_TR = {en: tr for tr, en in VIEW_FIELDS.items()}


class _Hook:
    """An English policy injected into the engine: called with the engine's view (and the
    hook's other arguments), it calls the policy with the English view and gives the
    engine its own types back (`_to_native`)."""

    def __init__(self, policy, world_: World):
        self.policy = policy
        self.world = world_

    def __call__(self, raw, *args):
        return _to_native(self.policy(View(raw, self.world), *args))


# ---------------------------------------------------------------------------
# Hidden truth
# ---------------------------------------------------------------------------


def _keyed(df: pd.DataFrame, C: int, positive: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(day, cell, units) → (increasing unique `day*C + cell`, total units);
    `positive` drops the return (negative) rows."""
    day = df["gun"].to_numpy(dtype=np.int64)
    cell = df["hucre"].to_numpy(dtype=np.int64)
    units = df["adet"].to_numpy(dtype=np.int64)
    if positive:
        m = units > 0
        day, cell, units = day[m], cell[m], units[m]
    key = day * C + cell
    if len(key) > 1 and not np.all(key[1:] > key[:-1]):
        key, inverse = np.unique(key, return_inverse=True)
        units = np.bincount(inverse, weights=units, minlength=len(key)).astype(np.int64)
    return key, units


def _find(ordered: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The position of `wanted` in `ordered` and the found mask."""
    if not len(ordered):
        return np.zeros(len(wanted), dtype=np.int64), np.zeros(len(wanted), dtype=bool)
    i = np.minimum(np.searchsorted(ordered, wanted), len(ordered) - 1)
    return i, ordered[i] == wanted


def truth_table(w: World, raw: dict) -> pd.DataFrame:
    """Cell-day hidden truth: `date, store_id, product_id` + `demand, own_sales,
    unmet_demand, substituted, permanent_loss` (int32; names from glossary/hidden.tsv).

    Rows: every cell-day with demand inside the window (2023-01-01 – 2025-12-31);
    sorted by (date, store_id, product_id) in canonical order. The definitions are the
    referee's (`retail_analytics.referee.unmet_demand_table`; its table is the
    `unmet_demand > 0` subset of this one):

        own_sales       = the positive row of raw `sales` − substitute sales received
        unmet_demand    = demand − own_sales
        permanent_loss  = the generator's hidden loss (after substitution, in the source cell)
        substituted     = unmet_demand − permanent_loss

    A substitute sale a cell receives from another cell (possibly on a cell-day without
    demand) = positive sales − own_sales; it is already in `sales`. If an identity does
    not hold (own sales exceed demand, permanent loss exceeds unmet demand or sits on a
    cell-day without demand) `RuntimeError`."""
    n = w.native
    demand = np.asarray(raw[_RAW_DEMAND])
    D, C = demand.shape
    first, last = _v4_tables.pencere()
    last = min(last, D - 1)
    demand_flat = demand.reshape(-1)

    s_key, own = _keyed(raw[_RAW_SALES], C, positive=True)
    i_key, substitute = _keyed(raw[_RAW_SUBSTITUTE], C)
    if len(i_key):
        pos, found = _find(s_key, i_key)
        if not found.all():
            raise RuntimeError("truth: substitute sales received on a cell-day without sales")
        own[pos] -= substitute
    over = (own > demand_flat[s_key]) | (own < 0)
    if over.any():
        raise RuntimeError(f"truth: own_sales exceeds demand or is negative: {int(over.sum())} cell-days")

    if first > last:
        key = np.zeros(0, dtype=np.int64)
    else:
        key = np.flatnonzero(demand_flat[first * C:(last + 1) * C] > 0) + first * C
    t = demand_flat[key].astype(np.int32)
    pos, found = _find(s_key, key)
    k = np.where(found, own[pos] if len(own) else 0, 0).astype(np.int32)
    del pos, found
    unmet = t - k

    g_key, g_units = _keyed(raw[_RAW_HIDDEN_LOSS], C)
    inside = (g_key >= first * C) & (g_key < (last + 1) * C)
    g_key, g_units = g_key[inside], g_units[inside]
    permanent = np.zeros(len(key), dtype=np.int32)
    pos, found = _find(key, g_key)
    if not found.all():
        raise RuntimeError(f"truth: permanent_loss on a cell-day without demand: {int((~found).sum())}")
    permanent[pos] = g_units
    if (permanent > unmet).any():
        raise RuntimeError(f"truth: permanent_loss exceeds unmet_demand: {int((permanent > unmet).sum())}")

    day, cell = key // C, key % C
    # Order: day, then (store_id, product_id) as the published tables (the generator's
    # ids sorted as text, which is the canonical order of the English ids)
    m = n.magazalar["magaza_id"].to_numpy().astype(str)[np.asarray(n.hucre_magaza)]
    u = n.urunler["urun_id"].to_numpy().astype(str)[np.asarray(n.hucre_sku)]
    rank = np.empty(C, dtype=np.int64)
    rank[np.lexsort((u, m))] = np.arange(C)
    p = np.argsort(day * C + rank[cell], kind="stable")
    raw_df = pd.DataFrame({
        "gun": day[p], "hucre": cell[p], "talep": t[p], "kendi_satis": k[p],
        "karsilanmayan": unmet[p], "ikameye_giden": (unmet - permanent)[p], "kalici_kayip": permanent[p],
    })
    df = _v4_tables.hucre_tablosu(n, raw_df).reset_index(drop=True)
    df = _english_frame("satis", df[["tarih", "magaza_id", "urun_id"]]).join(
        df[list(_TRUTH_TR)].rename(columns=_HIDDEN))
    for s in TRUTH_COLUMNS:
        df[s] = df[s].astype(np.int32)
    return df


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def _canonical(x):
    """A value that returns to JSON exactly (numpy numbers and arrays to lists); any
    other type `TypeError`: the key is built only from the defined form."""
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise TypeError(f"parameter keys must be str: {list(x)}")
        return {k: _canonical(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canonical(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_canonical(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        return _canonical(x.item())
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        if not np.isfinite(x):
            raise TypeError(f"a non-finite parameter: {x}")
        return x
    raise TypeError(f"a parameter type that does not enter the cache key: {type(x).__name__} ({x!r})")


def imports(path: Path, package: str) -> set[str]:
    """The full module names the file imports (AST; inside functions too; relative
    names under `package`; `from m import a` gives both `m` and `m.a`)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            base = ".".join([package] + ([d.module] if d.module else [])) if d.level else (d.module or "")
            names.add(base)
            names |= {f"{base}.{a.name}" for a in d.names}
    return names


def _package_modules(names: set[str], package: str, root: Path) -> set[str]:
    """The X in `names` of the form `package.X` that have a `root/X.py`."""
    prefix = package + "."
    return {a[len(prefix):].split(".")[0] for a in names if a.startswith(prefix)} & {
        p.stem for p in Path(root).glob("*.py")}


def shared_closure(case_files, shared_root: Path, seed=SHARED_SEED) -> list[str]:
    """The modules reached from `seed` + the shared modules the case files import, by
    the imports inside the shared package (sorted)."""
    shared_root = Path(shared_root)
    present = {p.stem for p in shared_root.glob("*.py")}
    todo = {m for m in seed if m in present}
    for p in case_files:
        todo |= _package_modules(imports(p, PACKAGE_NAME), SHARED_PACKAGE, shared_root)
    seen: set[str] = set()
    while todo:
        m = todo.pop()
        seen.add(m)
        new = _package_modules(imports(shared_root / f"{m}.py", SHARED_PACKAGE), SHARED_PACKAGE, shared_root)
        todo |= new - seen
    return sorted(seen)


def code_files() -> dict[str, Path]:
    """The files of the code digest: `<prefix>/<relative path>` → path (see RUN_MODULES)."""
    case_root, shared_root, v4_root, glossary_root = (
        Path(CODE_ROOTS[a]) for a in (PACKAGE_NAME, "shared", "v4", "glossary"))
    case = [case_root / f"{m}.py" for m in RUN_MODULES if (case_root / f"{m}.py").is_file()]
    files = {f"{PACKAGE_NAME}/{p.name}": p for p in case}
    for m in shared_closure(case, shared_root):
        files[f"shared/{m}.py"] = shared_root / f"{m}.py"
    for p in v4_root.glob("**/*.py"):
        if p.is_file() and "__pycache__" not in p.parts:
            files[f"v4/{p.relative_to(v4_root).as_posix()}"] = p
    for name in GLOSSARY_FILES:
        files[f"glossary/{name}"] = glossary_root / name
    files["glossary/glossary.py"] = Path(_glossary_module.__file__).resolve()
    return dict(sorted(files.items()))


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def code_digest() -> str:
    """sha256 of `code_files`' relative path + content (line ends LF)."""
    digest = hashlib.sha256()
    for name, path in code_files().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def data_fingerprint() -> list:
    """The identity of the v4 DuckDB file: name, size, modification time ("missing")."""
    path = Path(DATA_PATH)
    if not path.exists():
        return ["missing", path.name]
    d = path.stat()
    return [path.name, d.st_size, d.st_mtime_ns]


def _type_name(p) -> str:
    """The policy's type: a function's own full name, an object's class's (Lumoda's
    rules through their native type)."""
    if isinstance(p, _Native):
        p = p.native
    if inspect.isfunction(p) or inspect.ismethod(p) or inspect.isbuiltin(p):
        return f"{p.__module__}.{p.__qualname__}"
    return f"{type(p).__module__}.{type(p).__qualname__}"


POLICY_DEPTH = 5


def policy_identity(p, depth: int = POLICY_DEPTH) -> dict:
    """The identity the policy declares itself: the output of `parameters()` and the
    type + identity of the `base` policy it wraps (recursively). A policy with no
    declaration `{}`."""
    k = {}
    f = getattr(p, "parameters", None)
    if callable(f):
        k["parameters"] = f()
    b = getattr(p, "base", None)
    if b is not None:
        if depth <= 0:
            raise ValueError("policy_identity: the `base` chain is too deep")
        k["base_policy"] = {"class_name": _type_name(b), **policy_identity(b, depth - 1)}
    return k


def key_content(
    *, name: str, parameters: dict, initial_buy_ratio: float, record: bool,
    demand_seed: int | None, operations_seed: int, scale: str, n_days: int | None,
    types: dict, policies: dict | None = None,
) -> dict:
    """Everything that fixes a run (see the module note); also written to `meta`.
    `policies`: hook → `policy_identity` (not in the content if empty)."""
    extra = {"policies": _canonical(policies)} if policies else {}
    return {
        "name": name,
        "parameters": _canonical(parameters),
        "initial_buy_ratio": _ratio(initial_buy_ratio),
        "record": bool(record),
        "types": _canonical(types),
        **extra,
        "demand_seed": None if demand_seed is None else int(demand_seed),
        "operations_seed": int(operations_seed),
        "scale": scale,
        "n_days": None if n_days is None else int(n_days),
        "code": code_digest(),
        "data": data_fingerprint(),
        "versions": {p: _version(p) for p in ("numpy", "pandas", "pyarrow", "lightgbm", "scikit-learn")},
    }


def _digest(content: dict) -> str:
    text = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(**fields) -> str:
    """The sha256 of `key_content` (canonical JSON)."""
    return _digest(key_content(**fields))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def _select(df: pd.DataFrame, columns, products) -> pd.DataFrame:
    if products is not None:
        df = df[df["product_id"].astype(str).isin(set(map(str, products)))]
    if columns is not None:
        df = df[list(columns)]
    return df.reset_index(drop=True)


@dataclass
class Run:
    """The result of a run (see the module note)."""

    tables: dict
    truth: pd.DataFrame
    meta: dict
    logs: dict = field(default_factory=dict)
    from_cache: bool = False

    def table(self, name: str, columns=None, products=None) -> pd.DataFrame:
        """Table `name` (or "truth"), only `columns`, only `product_id ∈ products`."""
        return _select(self.truth if name == TRUTH else self.tables[name], columns, products)


class _LazyTables(Mapping):
    """`RunRecord.tables`: reads the table from Parquet on every access (keeps nothing)."""

    def __init__(self, record: "RunRecord"):
        self._r = record

    def __getitem__(self, name):
        if name not in self._r.meta["tables"]:
            raise KeyError(name)
        return self._r.table(name)

    def __iter__(self):
        return iter(self._r.meta["tables"])

    def __len__(self):
        return len(self._r.meta["tables"])


@dataclass
class RunRecord:
    """A run in the cache, lazy (`run(..., lazy=True)`): `meta` and the `logs` in
    memory; tables and hidden truth read from disk on demand
    (`table(name, columns, products)` reads only the needed columns and SKUs). A FULL
    run's tables are ~a few GB in memory; the grid cannot hold them at once. `load()`
    the full `Run`. The Parquet integrity is checked on reading (the lazy record only
    checks the files exist)."""

    folder: Path
    meta: dict
    logs: dict = field(default_factory=dict)
    from_cache: bool = True

    def _path(self, name: str) -> Path:
        return self.folder / ("truth.parquet" if name == TRUTH else f"table_{name}.parquet")

    def table(self, name: str, columns=None, products=None) -> pd.DataFrame:
        """Table `name` (or "truth"), only `columns`, only `product_id ∈ products` (a
        Parquet filter; the whole table never comes to memory)."""
        if name != TRUTH and name not in self.meta["tables"]:
            raise KeyError(name)
        filters = [("product_id", "in", sorted(set(map(str, products))))] if products is not None else None
        df = pd.read_parquet(self._path(name), columns=None if columns is None else list(columns),
                             filters=filters)
        return df.reset_index(drop=True)

    @property
    def tables(self) -> Mapping:
        return _LazyTables(self)

    @property
    def truth(self) -> pd.DataFrame:
        return self.table(TRUTH)

    def load(self) -> Run:
        return Run(tables={a: self.table(a) for a in self.meta["tables"]}, truth=self.truth,
                   meta=self.meta, logs=dict(self.logs), from_cache=self.from_cache)


def _peak_memory_gb() -> float | None:
    """The process's peak working set (GB): `GetProcessMemoryInfo` on Windows,
    `ru_maxrss` elsewhere."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (a, ctypes.c_size_t) for a in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            s = _Counters()
            s.cb = ctypes.sizeof(s)
            info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
            info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            # -1: the GetCurrentProcess pseudo handle (must pass as a 64-bit HANDLE)
            if not info(wintypes.HANDLE(-1), ctypes.byref(s), s.cb):
                return None
            return round(s.PeakWorkingSetSize / 2**30, 2)
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    except Exception:  # noqa: BLE001 — information only
        return None


def _folder(cache: Path, name: str, key: str) -> Path:
    return Path(cache) / f"{name}_{key[:20]}"


def _read(folder: Path, key: str) -> Run | None:
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("key") != key:
        return None
    try:
        tables = {name: pd.read_parquet(folder / f"table_{name}.parquet") for name in meta["tables"]}
        logs = {name: pd.read_parquet(folder / f"log_{name}.parquet") for name in meta["logs"]}
        truth = pd.read_parquet(folder / "truth.parquet")
    except Exception as e:  # noqa: BLE001 — missing or broken Parquet: delete, run again
        warnings.warn(f"deleting a broken run record ({type(e).__name__}): {folder}", stacklevel=3)
        shutil.rmtree(folder, ignore_errors=True)
        return None
    return Run(tables=tables, truth=truth, meta=meta, logs=logs, from_cache=True)


def _read_lazy(folder: Path, key: str) -> RunRecord | None:
    """The lazy form of `_read`: meta and key must match, every Parquet file must be
    there (if missing, the record is deleted and run again); only the logs are read."""
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("key") != key:
        return None
    files = ([folder / f"table_{a}.parquet" for a in meta["tables"]]
             + [folder / f"log_{a}.parquet" for a in meta["logs"]] + [folder / "truth.parquet"])
    try:
        if not all(d.is_file() for d in files):
            raise FileNotFoundError("missing Parquet")
        logs = {name: pd.read_parquet(folder / f"log_{name}.parquet") for name in meta["logs"]}
    except Exception as e:  # noqa: BLE001 — missing or broken: delete, run again
        warnings.warn(f"deleting a missing or broken run record ({type(e).__name__}): {folder}",
                      stacklevel=3)
        shutil.rmtree(folder, ignore_errors=True)
        return None
    return RunRecord(folder=folder, meta=meta, logs=logs, from_cache=True)


_PROCESS_START = time.time()


def _delete_leftovers(cache: Path) -> None:
    """Deletes the `.writing-*` folders started before this process (interrupted)."""
    for d in Path(cache).glob("*.writing-*"):
        try:
            if d.is_dir() and d.stat().st_mtime < _PROCESS_START:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _write(folder: Path, r: Run) -> None:
    """Writes to a temporary folder (`meta.json` last), then a single `os.replace`."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    temp = folder.with_name(folder.name + f".writing-{os.getpid()}")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir()
    for name, df in r.tables.items():
        df.to_parquet(temp / f"table_{name}.parquet", index=False, compression="zstd")
    for name, df in r.logs.items():
        df.to_parquet(temp / f"log_{name}.parquet", index=False, compression="zstd")
    r.truth.to_parquet(temp / "truth.parquet", index=False, compression="zstd")
    (temp / "meta.json").write_text(json.dumps(r.meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if folder.exists():                      # a half-written (meta-less) or stale record
        shutil.rmtree(folder)
    os.replace(temp, folder)


def _round_trip(r: Run) -> Run:
    """A Parquet round trip in memory: a cached and an uncached run return the same
    types."""
    import io

    def rt(df):
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        buffer.seek(0)
        return pd.read_parquet(buffer)

    return Run(tables={a: rt(d) for a, d in r.tables.items()}, truth=rt(r.truth),
               meta=r.meta, logs={a: rt(d) for a, d in r.logs.items()})


def run(
    replenishment=None,
    *,
    initial_buy_ratio: float = 1.0,
    demand_seed: int | None = None,
    operations_seed: int = SEED,
    name: str,
    parameters: dict,
    cache: Path | None = RUN_DIR,
    scale: str = "full",
    n_days: int | None = None,
    history: bool | None = None,
    lazy: bool = False,
    record: bool = True,
) -> Run | RunRecord:
    """Runs the v4 engine with the given replenishment policy (Lumoda's if not given) in
    the world with `initial_buy_ratio`; reads it from the cache without running if it is
    there. `cache=None` turns the cache off. `parameters` must carry EVERYTHING that fixes
    the policy's behaviour (module note). `scale`, `n_days` are for tests. `record`
    (enters the key): the initial allocation and the outlet transfer with recorders; if the
    policy has `attach`, the recorders are given to it. With `history` None it comes from
    the policy's `needs_history` (it does not change the output, does not enter the key).
    `lazy` (needs the cache): returns a `RunRecord` without loading the tables (does not
    enter the key)."""
    if not _NAME_PATTERN.match(name):
        raise ValueError(f"the run name must fit a file name: {name!r}")
    if lazy and cache is None:
        raise ValueError("a lazy run record needs the cache (cache=None given)")
    if scale not in SCALES:
        raise ValueError(f"the scale must be one of {sorted(SCALES)}: {scale!r}")
    initial_buy_ratio = _ratio(initial_buy_ratio)
    record = bool(record)
    types = {} if replenishment is None else {"replenishment": _type_name(replenishment)}
    identity = {} if replenishment is None else policy_identity(replenishment)
    content = key_content(name=name, parameters=parameters, initial_buy_ratio=initial_buy_ratio,
                          record=record, demand_seed=demand_seed, operations_seed=operations_seed,
                          scale=scale, n_days=n_days, types=types,
                          policies={"replenishment": identity} if identity else None)
    key = _digest(content)
    if cache is not None:
        _delete_leftovers(cache)
        k = (_read_lazy if lazy else _read)(_folder(cache, name, key), key)
        if k is not None:
            return k

    t0 = time.perf_counter()
    w = world(scale, initial_buy_ratio)
    recorders = {a: Recorder(lumoda(a)) for a in RECORDED} if record else {}
    hooks = {HOOKS[a]: _Hook(r, w) for a, r in recorders.items()}
    if replenishment is not None:
        hooks[HOOKS["replenishment"]] = _Hook(replenishment, w)
        attach = getattr(replenishment, "attach", None)
        if recorders and callable(attach):
            attach(recorders)
    if history is None:
        history = bool(getattr(replenishment, "needs_history", False))
    raw = _v4_simulate(w.native, _V4Policies(**hooks), gun_sayisi=n_days,
                       operasyon_tohumu=operations_seed, kayit_talep=True,
                       talep_tohumu=demand_seed, gecmis_kaydi=bool(history))
    t1 = time.perf_counter()
    truth = truth_table(w, raw)
    del raw[_RAW_DEMAND]
    tables = _english_tables(_v4_tables.hareket_tablolari(w.native, raw))
    del raw
    logs = {}
    for a, p in {**recorders, "replenishment": replenishment}.items():
        f = getattr(p, "log_table", None)
        if callable(f):
            logs[a] = pd.DataFrame(f()).reset_index(drop=True)
    meta = {
        "key": key,
        **content,
        "engine_seconds": round(t1 - t0, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "peak_memory_gb": _peak_memory_gb(),
        "tables": sorted(tables),
        "logs": sorted(logs),
        "row_counts": {a: len(d) for a, d in sorted(tables.items())} | {TRUTH: len(truth)},
        "truth_totals": {s: int(truth[s].to_numpy().sum(dtype=np.int64)) for s in TRUTH_COLUMNS},
    }
    r = Run(tables=tables, truth=truth, meta=meta, logs=logs)
    if cache is None:
        return _round_trip(r)
    folder = _folder(cache, name, key)
    _write(folder, r)
    del r, tables, truth
    if lazy:
        k = _read_lazy(folder, key)
        if k is None:
            raise RuntimeError(f"the run was written but cannot be read: {folder}")
        k.from_cache = False
        return k
    return _read_written(folder, key)


def _read_written(folder: Path, key: str) -> Run:
    """Reads a run just written (the returned run has the types of one read from the
    cache)."""
    k = _read(folder, key)
    if k is None:
        raise RuntimeError(f"the run was written but cannot be read: {folder}")
    k.from_cache = False
    return k


DIRTIED = ("sales", "stock", "shipment")


def published_form(tables: dict, scale: str) -> dict:
    """Adds the dirty records of publishing to the clean tables: the `kirlet` step of
    `uret.yayimla` (the same `kirli` stream, the same world; `yayimla` takes raw output
    and cannot be called, so the step is repeated and its equality with `yayimla` is
    tested on the SMALL world). The step works on the generator's own names: the three
    tables it touches go back to them (`_turkish_frame`) and come out relabelled again.
    The published form of the run with Lumoda + the default seeds + buy ratio 1.0 is the
    published v4."""
    w = world(scale)
    tr = {_TABLE_TR[a]: _turkish_frame(a, tables[a], w) for a in DIRTIED}
    dirty = _v4_dirty(_v4_streams(w.native.tohum)["kirli"], tr, w.native)
    out = dict(tables)
    for a in DIRTIED:
        out[a] = _english_frame(_TABLE_TR[a], dirty[_TABLE_TR[a]])
    return out
