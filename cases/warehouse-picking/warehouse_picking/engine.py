"""The one door to the measurement engine: the Turkish generator's logistics layer (`perakende_veri.lojistik`).

The plans are measured by the engine the Turkish edition measures them with (pinned with the generator in `data/`). The
engine speaks Turkish: Turkish table and column names, values (`magaza`, `online`, `sabah`) and ids (`M-T000123`,
`TP000`), and its hidden truth exists only in memory. This case reads English tables and writes English plans, so every
contact with `perakende_veri` is here and nowhere else:

- **Data.** The arms read the English logistics layer that `data/` relabels from the Turkish build
  (`data/output/en/logistics/<table>.parquet`; `LUMODA_LOGISTICS` overrides the folder). The layer's version and seed are
  in the Turkish build's `meta.json` (`LUMODA_TR_LOGISTICS`, default `../perakendeanalitigi/veri/cikti/v4_lojistik` next
  to this repo).
- **To the engine** (`engine_table`, `engine_plan`). Column names back through the glossary (`columns.tsv`), values
  back through `values.tsv` and ids back through `codes.tsv`; the names the published tables do not carry are in
  `glossary/library.tsv` (kind `wp_engine_column`). Row order and every number are kept. A name or value without a
  Turkish twin is a `KeyError`.
- **Back to English** (`measure_picking`). The engine's `ToplamaOlcumu` (`tur`, `emir`, `ozet`) becomes `tour`, `order` and
  `summary` (the summary keys: kind `wp_summary`). No number changes.
- **Constants** the modules need, under English names. The arm modules (`constants.ARM_MODULES`) import constants from
  here and nothing else.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from perakende_veri.lojistik import depo as _dc
from perakende_veri.lojistik import gizli as _hidden
from perakende_veri.lojistik import olc as _measure
from perakende_veri.lojistik import sabitler as _rules
from perakende_veri.lojistik import toplama as _picking
from perakende_veri.lojistik.tablolar import KATMAN_SURUMU as LAYER_VERSION
from retail_lab_data import glossary as _glossary

# --- The generator's constants, under English names --------------------------------------------------------
CART_VOLUME_DM3 = _rules.ARABA_HACMI_DM3
WALK_SPEED = _rules.YURUME_HIZI                      # m/sec
UNIT_PICK_SEC = _rules.ADET_ALMA_SN                  # sec per unit
SEARCH_SEC = dict(_hidden.ARAMA_SN)                  # shelf level → median search time (sec per line)
ONLINE_CUTOFF_MIN = _rules.ONLINE_KESIM_DK           # the carrier's cutoff for online orders
DC_READY_MIN = _rules.DEPO_HAZIR_DK                  # store orders must be picked by this minute
STORE_RELEASE_MIN = _rules.MAGAZA_EMIR_DUSME_DK      # store orders are released at this minute
WINDOW = _rules.PENCERE                              # the layer's first and last day
LAYER_SEED = _rules.LOJ_TOHUM
AISLE_LENGTH_M = _rules.DEPO_KORIDOR_BOYU_M
AISLE_PITCH_M = _rules.DEPO_KORIDOR_ARALIGI_M
BAY_WIDTH_M = _rules.TOPLAMA_BAY_M
PICK_AISLES = _rules.TOPLAMA_KORIDOR
PICK_BAYS = _rules.TOPLAMA_RAF
PICK_ZONE_X = _rules.DEPO_BOLGELERI["toplama"][0]    # left edge of the pick zone (m)
DISPATCH_POINT = _rules.DEPO_NOKTALARI["P-SEVK"]     # (x, y) every tour leaves from and returns to

# --- Where the layers are ----------------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[3]
TR_LAYER = Path(os.environ.get("LUMODA_TR_LOGISTICS")
                or _REPO.parent / "perakendeanalitigi" / "veri" / "cikti" / "v4_lojistik")
EN_LAYER = Path(os.environ.get("LUMODA_LOGISTICS") or _REPO / "data" / "output" / "en" / "logistics")

# --- Names ---------------------------------------------------------------------------------------------------
_G = _glossary.load()
_LIBRARY = {kind: {r["name_tr"]: r["name_en"] for r in _G.rows("library.tsv") if r["kind"] == kind}
            for kind in ("wp_engine_column", "wp_summary")}
_TABLES = {"pick_order": "toplama_emri", "pick_line": "toplama_satiri", "dc_location": "depo_lokasyon",
           "product_dimensions": "urun_fizik", "shift": "vardiya", "picker": "toplayici", "picking_setting": "toplama_ayar"}


def _inverse(d: Mapping[str, str], what: str) -> dict[str, str]:
    out = {v: k for k, v in d.items()}
    if len(out) != len(d):
        raise ValueError(f"glossary: two Turkish names share an English one: {what}")
    return out


def _columns(table_tr: str) -> dict[str, str]:
    """Turkish column → English, of a published table; of `toplama_ayar`, which is not published, from the library."""
    found = {c: e for (t, c), e in _G.columns.items() if t == table_tr}
    return found or {"ayirma_sn": _LIBRARY["wp_engine_column"]["ayirma_sn"]}


# the plan: the columns of `toplama_satiri` and `toplama_gerceklesen` and the ones only a plan has
_PLAN = (_columns("toplama_satiri")
         | {c: _columns("toplama_gerceklesen")[c] for c in ("tarih", "tur_no")}
         | {c: _LIBRARY["wp_engine_column"][c] for c in ("sira", "zincir", "serbest_dk", "oncelik")})
_TOUR = _columns("toplama_gerceklesen")
_ORDER = _columns("toplama_emri") | {c: _LIBRARY["wp_engine_column"][c] for c in ("bitis_dk", "kesimi_kacirdi")}
# Turkish column → the id kind or value domain of its values
_VALUES = {r["column_tr"]: r["domain"] for r in _G.rows("value_columns.tsv")
           if r["table_tr"] in _TABLES.values() and r["form"] in ("id", "value")} | {"zincir": "pick_order_id"}


@cache
def _prefixes(kind: str) -> dict[str, str]:
    """English prefix → Turkish prefix of an id kind; a joined id's prefix is that of both parts."""
    out = {}
    for (part, tr), en in _G.codes[kind].items():
        if part == "prefix":
            out[en] = tr
        elif part == "join":
            out |= {en + a: tr + b for a, b in _prefixes(_glossary.JOIN_REST[kind, tr]).items()}
    return out


def _turkish(value: str, kind: str) -> str:
    """The Turkish twin of an English value or id; `KeyError` if the glossary does not lead back to it."""
    if kind in _G.domains:
        return _inverse(_G.domains[kind], kind)[value]
    if kind == _glossary.PRODUCT_ID:
        model, colour, size = value.split("-")
        tr = f"{model}-{_inverse(_G.domains['colour_code'], 'colour_code')[colour]}-{_inverse(_G.domains['size'], 'size')[size]}"
    else:
        words = {en: tr for (part, tr), en in _G.codes[kind].items() if part == "word"}
        m = re.fullmatch(rf"(.*?)({_glossary.PREFIX_DIGITS})", value)
        tr = words[value] if value in words else _prefixes(kind)[m[1]] + m[2] if m else None
    if tr is None or _G.id(kind, tr) != value:
        raise KeyError(f"{kind}: no Turkish twin for {value!r}")
    return tr


def _translate(s: pd.Series, f, kind: str) -> pd.Series:
    """`f(value, kind)` on the distinct values only; categorical stays categorical."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return s.cat.rename_categories([f(str(x), kind) for x in s.cat.categories])
    code, distinct = pd.factorize(s)
    return pd.Series(np.array([f(str(x), kind) for x in distinct], object)[code], index=s.index, name=s.name)


def _to_turkish(df: pd.DataFrame, names: Mapping[str, str], what: str) -> pd.DataFrame:
    back = _inverse(names, what)
    if unknown := [c for c in df.columns if c not in back]:
        raise KeyError(f"{what}: no Turkish name for {unknown}")
    df = df.rename(columns=back)
    # `hedef` and `bolge` are not read by the picking engine; they are translated like the rest
    return df.assign(**{c: _translate(df[c], _turkish, _VALUES[c]) for c in df.columns if c in _VALUES})


def _english_value(value: str, kind: str) -> str:
    return _G.domains[kind][value] if kind in _G.domains else _G.id(kind, value)


def _to_english(df: pd.DataFrame, names: Mapping[str, str], what: str) -> pd.DataFrame:
    if unknown := [c for c in df.columns if c not in names]:
        raise KeyError(f"{what}: no English name for {unknown}")
    df = df.assign(**{c: _translate(df[c], _english_value, _VALUES[c]) for c in df.columns if c in _VALUES})
    return df.rename(columns=names)


# --- Data ------------------------------------------------------------------------------------------------------


@dataclass
class LogisticsData:
    """The layer's tables (English) and its seed: the hidden truth is built with it."""
    tables: dict[str, pd.DataFrame]
    seed: int


@dataclass
class PickingMeasurement:
    """The engine's picking measurement in English: per tour, per order, and the summary."""
    tour: pd.DataFrame
    order: pd.DataFrame
    summary: dict = field(default_factory=dict)


def read_seed(folder: Path = TR_LAYER) -> int:
    """The layer's seed from the Turkish build's `meta.json`; another layer version is a `ValueError`."""
    meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))
    if meta.get("katman_surumu") != LAYER_VERSION:
        raise ValueError(f"layer version {meta.get('katman_surumu')}, expected {LAYER_VERSION}")
    return int(meta["tohum"])


def data_identity(folder: Path = TR_LAYER) -> str:
    """Digest of the Turkish build's `meta.json`: the data the layer was built from."""
    return hashlib.sha256((Path(folder) / "meta.json").read_bytes()).hexdigest()[:16]


_translated: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}  # table → (last English frame, its Turkish twin)


def engine_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """An English table in the engine's form. The last one of each table is kept: the paths measure the same frames."""
    if name not in _translated or _translated[name][0] is not df:
        _translated[name] = df, _to_turkish(df, _columns(_TABLES[name]), name)
    return _translated[name][1]


def engine_plan(plan: pd.DataFrame) -> pd.DataFrame:
    """An English plan in the engine's form."""
    return _to_turkish(plan, _PLAN, "plan")


# --- Measurement ---------------------------------------------------------------------------------------------


def measure_picking(plan: pd.DataFrame, data: LogisticsData, path: int, days: Sequence[pd.Timestamp] | None = None) -> PickingMeasurement:
    """The plan measured on `path` by the engine (`olc.toplama_olc`). Path 0 is the published world."""
    tables = {_TABLES[name]: engine_table(name, df) for name, df in data.tables.items() if name in _TABLES}
    o = _measure.toplama_olc(engine_plan(plan), _measure.LojistikVeri(tables, data.seed), int(path), gunler=days)
    return PickingMeasurement(_to_english(o.tur, _TOUR, "tour"), _to_english(o.emir, _ORDER, "order"),
                              {_LIBRARY["wp_summary"][k]: v for k, v in o.ozet.items()})


@dataclass(frozen=True)
class HiddenTruth:
    """The path's hidden truth (`gizli.gizli_gercek`): only the measuring side reads it."""
    _truth: object

    def congestion_multiplier(self, active) -> np.ndarray:
        return self._truth.sikisiklik_carpani(active)

    def picker_speed(self, day, picker_no, minutes_into_shift) -> np.ndarray:
        return self._truth.toplayici_hizi(day, picker_no, minutes_into_shift)

    def search_sec(self, level, day, location_no) -> np.ndarray:
        return self._truth.arama_sn(level, day, location_no)


def hidden_truth(path: int, seed: int) -> HiddenTruth:
    return HiddenTruth(_hidden.gizli_gercek(path, seed))


def shift_roster(shift: pd.DataFrame, picker: pd.DataFrame) -> pd.DataFrame:
    """`weekday, shift, picker_id, picker_no, start_min, end_min`: who works which shift (the engine's roster)."""
    r = _picking.vardiya_kadrosu(engine_table("shift", shift), engine_table("picker", picker))
    return _to_english(r, _columns("vardiya") | _columns("toplayici"), "roster")


# --- For the toy world of the tests ------------------------------------------------------------------------


def make_dc_location() -> pd.DataFrame:
    return _to_english(_dc.depo_lokasyon_uret(), _columns("depo_lokasyon"), "dc_location")


def picker_table(shift: pd.DataFrame) -> pd.DataFrame:
    return _to_english(_picking.toplayici_tablosu(_to_turkish(shift, _columns("vardiya"), "shift")), _columns("toplayici"), "picker")


# --- Code identities (the runner's keys) ----------------------------------------------------------------------


def _source(module) -> bytes:
    return Path(inspect.getsourcefile(module)).read_bytes().replace(b"\r\n", b"\n")


def _sources(*modules) -> str:
    return hashlib.sha256(b"\0".join(map(_source, modules))).hexdigest()[:16]


def rules_identity() -> str:
    """The generator's constants: they enter the arm key."""
    return _sources(_rules)


def measurement_identity() -> str:
    """The engine's measurement code and this adapter: they enter the measurement key."""
    return _sources(_measure, _picking, _hidden, _dc, _rules, sys.modules[__name__])
