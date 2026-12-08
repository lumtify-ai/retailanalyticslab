"""The one door to the measurement engine: the Turkish generator's logistics layer (`perakende_veri.lojistik`).

The arms are measured by the engine the Turkish edition measures them with (`perakende_veri.lojistik.olc`,
pinned with the generator in `data/`). The engine speaks Turkish: Turkish table and column names, Turkish
values (`DEPO`, `kamyon`, `parsiyel`) and ids (`T000123`, `M001`), and its hidden truth exists only in memory.
This case reads English tables and writes English plans, so every contact with `perakende_veri` is here and
nowhere else:

- **Data** (`read`, `LogisticsData`). The arms read the English logistics layer that `data/` relabels from the
  Turkish build (`data/output/en/logistics/<table>.parquet`; `LUMODA_LOGISTICS` overrides the folder). The
  engine measures on the Turkish build itself (`LUMODA_TR_LOGISTICS`, default
  `../perakendeanalitigi/veri/cikti/v4_lojistik` next to this repo): its route tables, read as the Turkish
  runner reads them (`LojistikVeri` with the seed and layer version of the build's `meta.json`; only the eight
  tables of the route core, not the 3.5 GB of the others). The two editions have the same rows in the same
  order; `read` checks the row counts and that the English delivery ids are the Turkish ones through the
  glossary.
- **Plans to the engine** (`engine_plan`). Column names back through the glossary (`columns.tsv`, table
  `lumoda_rota`); `vehicle_type` values back through `values.tsv` (domain `vehicle_type`: `part_load` →
  `parsiyel`); ids back through `codes.tsv` (`delivery_id` D → T, `location` DC → DEPO). The reverse maps are
  built from the forward glossary (`retail_lab_data.glossary`) on the Turkish tables' own ids; a value without
  a Turkish twin is a `KeyError`.
- **Measurements to English** (`RouteMeasurement`). The engine's `RotaOlcumu` (`sefer`, `durak`, `parsiyel`,
  `ozet`) becomes `trips`, `stops`, `part_load` and `summary`: column names through the glossary where the
  layer publishes the same table (`lumoda_rota_maliyet` → `lumoda_route_cost`, `lumoda_rota_durak` →
  `lumoda_route_stop`), the rest and the summary keys through `glossary/library.tsv` (kinds `ro_engine_column`,
  `ro_summary`); values and ids forward through the glossary. No number changes.
- **Constants** the arm modules need, under English names (`DC_READY_MIN`, `HIRE_PREMIUM`,
  `LUMODA_FIRST_ARRIVAL_MIN`, `PART_LOAD_THRESHOLD_KM`).

Rule R4 (the Turkish `tests/test_sizinti.py`): the arm modules (`constants.ARM_MODULES`) take nothing from the
generator but its rule constants. Here they import no `perakende_veri` at all; they import the constants from
this module, and nothing else from it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from perakende_veri.lojistik import gizli as _hidden
from perakende_veri.lojistik import olc as _measure
from perakende_veri.lojistik import rota as _route
from perakende_veri.lojistik import sabitler as _rules
from perakende_veri.lojistik.olc import LojistikVeri as _EngineData
from perakende_veri.lojistik.tablolar import KATMAN_SURUMU as LAYER_VERSION
from retail_lab_data import glossary as _glossary

# --- The generator's rule constants, under English names (the arm modules' only import from here) ---------
DC_READY_MIN = _rules.DEPO_HAZIR_DK                 # no vehicle leaves the DC before this minute of its date
HIRE_PREMIUM = _rules.KIRALIK_PRIM                  # a hired vehicle's trip charge × this
LUMODA_FIRST_ARRIVAL_MIN = _rules.LUMODA_ILK_VARIS_DK  # Lumoda plans its first stop at this minute
PART_LOAD_THRESHOLD_KM = _rules.PARSIYEL_ESIK_KM    # Lumoda sends stores beyond this road km by part load
LAYER_SEED = _rules.LOJ_TOHUM

# --- Where the layers are ---------------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[3]
TR_LAYER = Path(os.environ.get("LUMODA_TR_LOGISTICS")
                or _REPO.parent / "perakendeanalitigi" / "veri" / "cikti" / "v4_lojistik")
EN_LAYER = Path(os.environ.get("LUMODA_LOGISTICS") or _REPO / "data" / "output" / "en" / "logistics")

# --- Names the glossary's published tables do not carry (glossary/library.tsv, kinds ro_engine_column and
# ro_summary) ----------------------------------------------------------------------------------------------
# engine frame → (the published table that names most of its columns, the extra columns)
_FRAMES = {
    "sefer": ("lumoda_rota_maliyet", {"surus_dk": "driving_min", "mola_dk": "break_min",
                                      "dinlenme_dk": "rest_min", "bosaltma_dk": "unload_min"}),
    "durak": ("lumoda_rota_durak", {"bosaltma_dk": "unload_min"}),
    "parsiyel": (None, {"tarih": "date", "teslimat_id": "delivery_id", "hedef": "destination", "kaynak": "source",
                        "pay": "share", "palet": "pallets", "km": "km", "tl": "cost_try"}),
}
SUMMARY_KEYS = {
    "km": "km", "sure_saat": "duration_h", "tl": "cost_try", "tl_rota": "cost_routed_try",
    "tl_parsiyel": "cost_part_load_try", "rota": "trips", "kiralik_rota": "hired_trips", "teslimat": "deliveries",
    "parsiyel_teslimat": "part_load_deliveries", "pencere_ihlali": "window_breaches",
    "kapasite_ihlali": "capacity_breaches", "surucu_ihlali": "driver_breaches", "gun_kayan": "day_slips",
    "zamaninda_pay": "on_time_share", "hacim_dolulugu": "volume_fill", "hacim_dolulugu_oz": "volume_fill_own",
}
# the engine's plan columns (`rota.PLAN_SUTUNLARI` and the optional `pay`), named by the `lumoda_rota` table
_PLAN_TABLE = "lumoda_rota"
# columns holding ids or values, per engine frame: column → id kind or value domain
_VALUE_COLUMNS = {
    "sefer": {"kaynak": "location", "arac_tipi": "vehicle_type"},
    "durak": {"teslimat_id": "delivery_id", "hedef": "location"},
    "parsiyel": {"teslimat_id": "delivery_id", "hedef": "location", "kaynak": "location"},
    "plan": {"kaynak": "location", "arac_tipi": "vehicle_type", "teslimat_id": "delivery_id"},
}


@dataclass
class RouteMeasurement:
    """The engine's route measurement (`RotaOlcumu`) in English."""
    trips: pd.DataFrame      # per trip (the engine's `sefer`)
    stops: pd.DataFrame      # per routed plan row: a delivery or its share (`durak`)
    part_load: pd.DataFrame  # per part-load plan row (`parsiyel`)
    summary: dict            # (`ozet`)


@dataclass(eq=False)
class Names:
    """The glossary's translations of the engine's names and values, both ways (built once per data)."""
    tables: dict[str, str]                     # Turkish table → English
    columns: dict[str, dict[str, str]]         # engine frame → Turkish column → English
    values: dict[str, dict[str, str]]          # id kind / value domain → Turkish → English
    back: dict[str, dict[str, str]] = field(default_factory=dict)  # the same, English → Turkish

    def __post_init__(self):
        self.back = {k: _inverse(v, k) for k, v in self.values.items()}


def _inverse(d: dict[str, str], what: str) -> dict[str, str]:
    out = {v: k for k, v in d.items()}
    if len(out) != len(d):
        raise ValueError(f"glossary: two Turkish {what} values share an English name")
    return out


@dataclass(eq=False)
class LogisticsData:
    """The published logistics layer: `tables` the English tables the case reads (the arms see only these),
    `seed` the layer's seed (the hidden truth is built with it), and the engine's own copy of the route tables
    (Turkish, from the Turkish build), with the glossary's translations."""
    tables: dict[str, pd.DataFrame]
    seed: int
    engine_data: _EngineData
    names: Names


def _names(g: _glossary.Glossary, tr_tables: dict[str, pd.DataFrame]) -> Names:
    tables = g.tables
    cols = {}
    for frame, (published, extra) in _FRAMES.items():
        m = dict(extra)
        if published is not None:
            m = {c: e for (t, c), e in g.columns.items() if t == published} | m
        cols[frame] = m
    cols["plan"] = {c: e for (t, c), e in g.columns.items() if t == _PLAN_TABLE}
    nodes = tr_tables["dugum"].dugum_id
    values = {
        "delivery_id": {t: g.id("delivery_id", t) for t in tr_tables["teslimat"].teslimat_id},
        "location": {x: g.id("location", x) for x in nodes},
        "vehicle_type": dict(g.domains["vehicle_type"]),
    }
    return Names(tables=tables, columns=cols, values=values)


def _read_meta(tr_dir: Path) -> dict:
    mp = Path(tr_dir) / "meta.json"
    if not mp.exists():
        raise FileNotFoundError(f"{mp} missing: the engine measures on the Turkish build (LUMODA_TR_LOGISTICS)")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("katman_surumu") != LAYER_VERSION:
        raise ValueError(f"layer version {m.get('katman_surumu')}, expected {LAYER_VERSION} ({mp})")
    return m


def read(tables: Sequence[str], en_dir: Path = EN_LAYER, tr_dir: Path = TR_LAYER) -> LogisticsData:
    """The English tables `tables` and the engine's route tables (the Turkish runner's `rota_verisi`: meta,
    version, seed). The English and Turkish route tables must have the same rows (counts, delivery ids through
    the glossary): otherwise `ValueError`."""
    g = _glossary.load()
    en_dir, tr_dir = Path(en_dir), Path(tr_dir)
    meta = _read_meta(tr_dir)
    to_tr = {e: t for t, e in g.tables.items()}
    tr_tables = {t: pd.read_parquet(tr_dir / "parquet" / f"{t}.parquet") for t in _route.TABLO_ADLARI}
    en_tables = {t: pd.read_parquet(en_dir / f"{t}.parquet") for t in tables}
    for t in tables:
        tr = to_tr.get(t)
        if tr in tr_tables and len(tr_tables[tr]) != len(en_tables[t]):
            raise ValueError(f"{t}: {len(en_tables[t])} English rows, {len(tr_tables[tr])} in the Turkish build")
    names = _names(g, tr_tables)
    if "delivery" in en_tables:
        ids = tr_tables["teslimat"].teslimat_id.map(names.values["delivery_id"])
        if not (ids.to_numpy() == en_tables["delivery"].delivery_id.to_numpy()).all():
            raise ValueError("the English delivery table is not the Turkish build's, row by row")
    return LogisticsData(tables=en_tables, seed=int(meta["tohum"]),
                         engine_data=_EngineData(tr_tables, tohum=int(meta["tohum"])), names=names)


def data_identity(tr_dir: Path = TR_LAYER) -> str:
    """The sha256 of the Turkish build's `meta.json`: the data the engine measures on."""
    return hashlib.sha256((Path(tr_dir) / "meta.json").read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------------------------------------


def _map(s: pd.Series, d: dict[str, str], what: str) -> pd.Series:
    out = s.map(d)
    missing = out.isna() & s.notna()
    if missing.any():
        raise KeyError(f"{what}: no glossary twin for {sorted(set(map(str, s[missing])))[:5]}")
    return out.astype(object)


def engine_plan(plan: pd.DataFrame, data: LogisticsData) -> pd.DataFrame:
    """An English plan in the engine's form: Turkish columns, values and ids (module note). The row order and
    every number are kept."""
    back = {e: t for t, e in data.names.columns["plan"].items()}
    p = plan.rename(columns=back)
    for col, kind in _VALUE_COLUMNS["plan"].items():
        if col in p:
            p[col] = _map(p[col], data.names.back[kind], f"plan.{col}")
    return p


def _english(frame: str, df: pd.DataFrame, data: LogisticsData) -> pd.DataFrame:
    df = df.copy()
    for col, kind in _VALUE_COLUMNS[frame].items():
        if col in df:
            df[col] = _map(df[col], data.names.values[kind], f"{frame}.{col}")
    names = data.names.columns[frame]
    unknown = [c for c in df.columns if c not in names]
    if unknown:
        raise KeyError(f"engine frame {frame}: no English name for {unknown}")
    return df.rename(columns=names)


def english_measurement(o: _route.RotaOlcumu, data: LogisticsData) -> RouteMeasurement:
    unknown = [k for k in o.ozet if k not in SUMMARY_KEYS]
    if unknown:
        raise KeyError(f"engine summary: no English name for {unknown}")
    return RouteMeasurement(trips=_english("sefer", o.sefer, data), stops=_english("durak", o.durak, data),
                            part_load=_english("parsiyel", o.parsiyel, data),
                            summary={SUMMARY_KEYS[k]: v for k, v in o.ozet.items()})


# ---------------------------------------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------------------------------------


def measure_routes(plan: pd.DataFrame, data: LogisticsData, path: int) -> RouteMeasurement:
    """The plan measured on `path` (the engine's `olc.rota_olc`: the hidden truth of the path, built in memory
    with the layer's seed). Path 0 is the published world."""
    return english_measurement(_measure.rota_olc(engine_plan(plan, data), data.engine_data, int(path)), data)


def planned_routes(plan: pd.DataFrame, data: LogisticsData) -> RouteMeasurement:
    """The plan's planned schedule: the engine's measurement core with every multiplier 1
    (`rota.rota_olc_cekirdek(plan, tables, None)`)."""
    o = _route.rota_olc_cekirdek(engine_plan(plan, data), data.engine_data.tablolar, None)
    return english_measurement(o, data)


def on_paths(measure_fn: Callable, plan, data: LogisticsData, paths: Sequence[int], **kw) -> pd.DataFrame:
    """`measure_fn(plan, data, path, **kw)` on every path; one summary per path (index `path`): the engine's
    `olc.yollarda_olc`."""
    rows = [{"path": int(y), **measure_fn(plan, data, int(y), **kw).summary} for y in paths]
    return pd.DataFrame(rows).set_index("path")


# ---------------------------------------------------------------------------------------------------------
# Code identities (the runner's cache keys)
# ---------------------------------------------------------------------------------------------------------


def _source(module) -> bytes:
    return Path(inspect.getsourcefile(module)).read_bytes().replace(b"\r\n", b"\n")


def rules_source() -> bytes:
    """The generator's rule constants (`perakende_veri.lojistik.sabitler`): they enter the plan key."""
    return _source(_rules)


def measurement_sources() -> list[bytes]:
    """The engine's measurement code (`olc`, `rota`, `gizli`, `sabitler`) and this adapter."""
    import sys
    return [_source(m) for m in (_measure, _route, _hidden, _rules, sys.modules[__name__])]
