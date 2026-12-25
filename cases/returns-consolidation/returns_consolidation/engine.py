"""The one door of this case to the generator's logistics layer (`perakende_veri.lojistik`).

The returns are measured by the engine the Turkish edition measures them with (pinned with the generator in `data/`). It speaks Turkish, so every contact
with it is here: this module reads English tables, hands the engine their Turkish twins and gives its answer back in English. No number changes on the way.
The general part of the translation (values, ids, the layer's seed) is the picking case's adapter, `warehouse_picking.engine`; here is what the returns need
besides:

- **Constants** under English names, and `slot_on`, the lookup of a product's slot on a day. The arm modules (`constants.ARM_MODULES`) take only these
  (`FREE`) from here.
- **The returns measurement** (`measure_returns`): `iade_olc` on an English plan. Its table per carton has the columns of the published
  `returns_processing_actual`; the names of its summary are in `glossary/library.tsv` (kind `rc_summary`).
- **The layer**: `read_layer` reads only the tables the arms and the engine need, `published_hours` the labour of the published record.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from perakende_veri.lojistik import depo as _dc
from perakende_veri.lojistik import fizik as _physical
from perakende_veri.lojistik import gizli as _hidden
from perakende_veri.lojistik import iade as _returns
from perakende_veri.lojistik import olc as _measure
from perakende_veri.lojistik import rastgele as _random
from perakende_veri.lojistik import sabitler as _rules
from warehouse_picking import engine as _pe
from warehouse_picking.engine import AISLE_LENGTH_M, CART_VOLUME_DM3, EN_LAYER, WALK_SPEED, LogisticsData, read_seed

# --- The generator's constants, under English names --------------------------------------------------------
PATHS = tuple(_rules.YOLLAR)
USABLE_SHARE = _rules.KOLI_KULLANILABILIR_PAY              # the share of a carton's volume that is used
CLOSING_SEC = _rules.KOLI_KAPAMA_SN                        # sec to close a carton
RETURNS_XY = tuple(map(float, _rules.DEPO_NOKTALARI["P-IADE"]))  # (x, y) of the returns desk
DELIVERY_MINUTES = tuple(_rules.IADE_KARGO_SAATLERI)       # the minutes of the day the carrier comes with returns
CARTON_TYPES = {_pe._G.domains["carton_type"][k]: tuple(v) for k, v in _rules.KOLI_TIPLERI.items()}  # width, length, height (cm), kg, cost

# What the arm modules may import from here (tests/test_leakage.py)
FREE = ("AISLE_LENGTH_M", "CART_VOLUME_DM3", "PATHS", "RETURNS_XY", "USABLE_SHARE", "slot_on")

# --- Names ---------------------------------------------------------------------------------------------------
_TABLES = {"return_arrival": "iade_gelis", "product_dimensions": "urun_fizik", "carton_type": "koli_tipi", "dc_location": "depo_lokasyon", "slotting": "yerlesim"}
_ACTUAL = "iade_isleme_gerceklesen"
_ROWS = _pe._G.rows("value_columns.tsv")
_KINDS = {t: {r["column_tr"]: r["domain"] for r in _ROWS if r["table_tr"] == t and r["form"] in ("id", "value")} for t in (*_TABLES.values(), _ACTUAL)}
_SUMMARY = {r["name_tr"]: r["name_en"] for r in _pe._G.rows("library.tsv") if r["kind"] == "rc_summary"}


@cache
def _return_prefixes() -> tuple[str, str, str, str]:
    """(online, closed store) prefixes of a return id, English and Turkish."""
    online, store = (next((en, tr) for (part, tr), en in _pe._G.codes["return_id"].items() if part == "join" and tr == x) for x in ("O-", "K-"))
    return online[0], store[0], online[1], store[1]


def _turkish(value: str, kind: str) -> str:
    """The Turkish twin of an English value or id; `KeyError` if the glossary does not lead back to it."""
    if kind != "return_id":
        return _pe._turkish(value, kind)
    online, store, online_tr, store_tr = _return_prefixes()
    if value.startswith(store):
        shop, day, product = value[len(store):].split("-", 2)
        tr = f"{store_tr}{_pe._turkish(shop, 'store_id')}-{day}-{_product_tr(product)}"
    elif value.startswith(online):
        tr = online_tr + _pe._turkish(value[len(online):], "receipt_line_id")
    else:
        raise KeyError(f"return_id: no Turkish twin for {value!r}")
    if _pe._G.id(kind, tr) != value:
        raise KeyError(f"return_id: no Turkish twin for {value!r}")
    return tr


@cache
def _product_tr(product: str) -> str:
    return _pe._turkish(product, "product_id")


def _to_turkish(df: pd.DataFrame, table_tr: str) -> pd.DataFrame:
    """Column names, values and ids back to Turkish; row order and every number are kept."""
    df = df.rename(columns=_pe._inverse(_pe._columns(table_tr), table_tr))
    kinds = _KINDS[table_tr]
    return df.assign(**{c: _pe._translate(df[c], _turkish, kinds[c]) for c in df.columns if c in kinds})


def _to_english(df: pd.DataFrame, table_tr: str) -> pd.DataFrame:
    names, kinds = _pe._columns(table_tr), _KINDS[table_tr]
    if unknown := [c for c in df.columns if c not in names]:
        raise KeyError(f"{table_tr}: no English name for {unknown}")
    return df.assign(**{c: _pe._translate(df[c], _pe._english_value, kinds[c]) for c in df.columns if c in kinds}).rename(columns=names)


_translated: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}  # table → (last English frame, its Turkish twin)


def engine_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """An English table in the engine's form. The last one of each table is kept: the arms are measured on the same frames."""
    if name not in _translated or _translated[name][0] is not df:
        _translated[name] = df, _to_turkish(df, _TABLES[name])
    return _translated[name][1]


# --- For the arms ------------------------------------------------------------------------------------------------


def slot_on(slotting: pd.DataFrame, product_id, date) -> np.ndarray:
    """The `location_id` valid for every (product, date); NaN where the slotting has none (`pd.isna`)."""
    back = _pe._inverse(_pe._columns("yerlesim"), "slotting")
    return _dc.lokasyon_ata(slotting.rename(columns=back), product_id, date)


# --- Measurement ---------------------------------------------------------------------------------------------


@dataclass
class ReturnsMeasurement:
    """The engine's returns measurement in English: per carton, and the summary."""
    carton: pd.DataFrame
    summary: dict = field(default_factory=dict)


def engine_plan(plan: pd.DataFrame, arrival: pd.DataFrame) -> pd.DataFrame:
    """An English carton plan in the engine's form: the published columns of the actual record and the return id. The return ids are looked up in the
    translated `return_arrival`: there are over a million of them."""
    ids = pd.Series(engine_table("return_arrival", arrival).iade_id.to_numpy(object), index=arrival.return_id.to_numpy(object))
    tr = ids.reindex(plan.return_id).to_numpy(object)
    if pd.isna(tr).any():
        raise ValueError("the plan has a return that did not arrive")
    names = _pe._inverse(_pe._columns(_ACTUAL), _ACTUAL)
    kinds = _KINDS[_ACTUAL]
    out = plan[["date", "carton_no", "carton_type", "units", "target_location_id"]].rename(columns=names)
    out = out.assign(**{c: _pe._translate(out[c], _turkish, kinds[c]) for c in out.columns if c in kinds})
    out.insert(3, "iade_id", tr)
    return out


def measure_returns(plan: pd.DataFrame, data: LogisticsData, path: int, days: Sequence[pd.Timestamp] | None = None) -> ReturnsMeasurement:
    """The plan measured on `path` by the engine (`olc.iade_olc`). Path 0 is the published world. It stops at a carton over its limits, and unless every return
    of `days` is packed exactly once."""
    tables = {tr: engine_table(name, data.tables[name]) for name, tr in _TABLES.items()}
    o = _measure.iade_olc(engine_plan(plan, data.tables["return_arrival"]), _measure.LojistikVeri(tables, data.seed), int(path), days)
    return ReturnsMeasurement(_to_english(o.koli, _ACTUAL), {_SUMMARY[k]: v for k, v in o.ozet.items()})


# --- The layer -----------------------------------------------------------------------------------------------------


def read_layer(tables: Sequence[str], folder: Path = EN_LAYER) -> LogisticsData:
    """Only `tables` of the published layer; the whole layer would take 2.3 GB per worker."""
    return LogisticsData({name: pd.read_parquet(Path(folder) / f"{name}.parquet") for name in tables}, read_seed())


def published_hours(window: Sequence[str]) -> float:
    """The labour of the published record (path 0) in the window, in hours."""
    t = pd.read_parquet(EN_LAYER / "returns_processing_actual.parquet", columns=["date", "labour_sec"])
    return float(t.labour_sec[t.date.between(*map(pd.Timestamp, window))].sum() / 3600)


# --- For the toy world of the tests ------------------------------------------------------------------------


def make_dc_location() -> pd.DataFrame:
    return _to_english(_dc.depo_lokasyon_uret(), "depo_lokasyon")


def make_carton_type() -> pd.DataFrame:
    return _to_english(_physical.koli_tipi_tablosu(), "koli_tipi")


# --- Code identity (the runner's keys) ------------------------------------------------------------------------


def measurement_identity() -> str:
    """The engine's returns code, the generator's constants and both adapters: they enter the measurement key."""
    return _pe._sources(_measure, _returns, _hidden, _random, _dc, _physical, _rules, _pe, sys.modules[__name__])


__all__ = ["AISLE_LENGTH_M", "CARTON_TYPES", "CART_VOLUME_DM3", "CLOSING_SEC", "DELIVERY_MINUTES", "EN_LAYER", "FREE", "LogisticsData", "PATHS", "RETURNS_XY",
           "ReturnsMeasurement", "USABLE_SHARE", "WALK_SPEED", "engine_plan", "engine_table", "make_carton_type", "make_dc_location", "measure_returns",
           "measurement_identity", "published_hours", "read_layer", "slot_on"]
