"""The one door of this case to the generator's logistics layer (`perakende_veri.lojistik`).

The networks are measured by the engine the Turkish edition measures them with (pinned with the generator in `data/`). It speaks Turkish, so every contact
with it is here: this module reads English tables, hands the engine their Turkish twins and gives its answer back in English. No number changes on the way.
The general part of the translation (values, ids, the layer's seed) is the picking case's adapter, `warehouse_picking.engine`. The sales simulation has a
door of its own, `sales_engine`.

- **The network measurement** (`measure_network`): `olc.ag_olc`. It plans the last leg of every open facility with Lumoda's rule; the case replaces that rule.
  The engine takes no rule as an argument, so the rule is put in its place for the length of the call, wrapped so that it sees and returns English frames.
- **Lumoda's rule** (`lumoda_plan`) with its distance limit as an argument.
- **Assignment and days** (`fast_assignment`, `resolve_assignment`, `target_days`), the part-load tariff, the driving time with breaks and rests, the count of
  cartons and pallets.
- The names of the frames and of the summary are in `glossary/library.tsv` (kinds `nd_engine_column`, `nd_summary`) and, for the route measurement, the names
  the route case gives them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from perakende_veri.lojistik import ag as _network
from perakende_veri.lojistik import fizik as _physical
from perakende_veri.lojistik import olc as _measure
from perakende_veri.lojistik import rota as _route
from perakende_veri.lojistik import sabitler as _rules
from perakende_veri.lojistik import tasima as _transport
from route_optimisation import engine as _re
from route_optimisation.engine import RouteMeasurement
from warehouse_picking import engine as _pe
from warehouse_picking.engine import EN_LAYER, LogisticsData, data_identity, read_seed

# --- The generator's constants, under English names --------------------------------------------------------
GEBZE = _network.GEBZE                                   # today's DC as a facility; always open
DC = _pe._G.id("location", _network.DEPO_DUGUM)          # the same DC as a node
CROSS_DOCK = _pe._english_value(_network.AKTARMA, "facility_type")
LINEHAUL_VEHICLE = _pe._english_value(_network.ANA_HAT_ARACI, "vehicle_type")
PART_LOAD = _pe._english_value(_route.PARSIYEL, "vehicle_type")
PART_LOAD_THRESHOLD_KM = _rules.PARSIYEL_ESIK_KM         # Lumoda sends stores beyond this road km by part load
HIRE_PREMIUM = _rules.KIRALIK_PRIM                       # a hired vehicle's trip charge × this
FACILITY_LIFE_YEARS = _rules.TESIS_OMRU_YIL              # the opening cost is spread over this many years
TRANSIT_THRESHOLDS_KM = tuple(_rules.TRANSIT_ESIKLERI_KM)  # straight-line km up to which goods take 1, 2, 3 days
VEHICLE_PALLETS = {_pe._english_value(k, "vehicle_type"): v[0] for k, v in _rules.ARAC_TIPLERI.items()}
VEHICLE_TYPES = {_pe._english_value(k, "vehicle_type"): {"pallets": v[0], "km_try": v[3], "trip_try": v[4], "driver_hour_try": v[5]} for k, v in _rules.ARAC_TIPLERI.items()}
CANDIDATE_FACILITIES = {k: {"annual_fixed_cost_try": v[4], "opening_cost_try": v[5], "capacity_pallets_per_week": v[6], "handling_cost_per_pallet_try": v[7]}
                        for k, v in _rules.ADAY_TESISLER.items()}
PART_LOAD_TARIFF = tuple(_rules.PARSIYEL_TARIFE)         # (from km, to km, TRY per pallet)
LAYER_SEED = _rules.LOJ_TOHUM

# the engine's modules whose code decides a measurement, and the ones a route plan depends on: digested by the runner
MEASUREMENT_MODULES = tuple(f"perakende_veri.lojistik.{m}" for m in ("ag", "olc", "rota", "gizli", "rastgele", "tasima", "fizik", "sabitler"))

# --- Names -----------------------------------------------------------------------------------------------------
_LIBRARY = {kind: {r["name_tr"]: r["name_en"] for r in _pe._G.rows("library.tsv") if r["kind"] == kind} for kind in ("nd_engine_column", "nd_summary")}
_TABLES = {en: tr for tr, en in _pe._G.tables.items() if tr in _network.TABLO_ADLARI}
TABLES = tuple(_TABLES)  # the English names of the tables a network measurement reads
_KINDS: dict[str, dict[str, str]] = {}
for _r in _pe._G.rows("value_columns.tsv"):
    if _r["form"] in ("id", "value"):
        _KINDS.setdefault(_r["table_tr"], {})[_r["column_tr"]] = _r["domain"]
_FRAMES = {name: ({c: e for (t, c), e in _pe._G.columns.items() if t == published} if published else {}) | extra for name, (published, extra) in _re._FRAMES.items()}
_FRAME_KINDS = dict(_re._VALUE_COLUMNS)
_NETWORK_KINDS = {"teslimat_id": "delivery_id", "hedef": "location", "tesis_id": "location", "tur": "facility_type"}
_STORE = {"magaza_id": "store_id", "sehir": "city"}


def _turkish(value: str, kind: str) -> str:
    """`warehouse_picking.engine._turkish`; a location is a word (DC, a facility) or a store."""
    if kind == "location" and value not in _pe._G.codes["location"].values():
        kind = "store_id"
    return _pe._turkish(value, kind)


def _in_turkish(df: pd.DataFrame, names: Mapping[str, str], kinds: Mapping[str, str], what: str) -> pd.DataFrame:
    back = _pe._inverse(names, what)
    if unknown := [c for c in df.columns if c not in back]:
        raise KeyError(f"{what}: no Turkish name for {unknown}")
    df = df.rename(columns=back)
    return df.assign(**{c: _pe._translate(df[c], _turkish, k) for c, k in kinds.items() if c in df})


def _in_english(df: pd.DataFrame, names: Mapping[str, str], kinds: Mapping[str, str], what: str) -> pd.DataFrame:
    if unknown := [c for c in df.columns if c not in names]:
        raise KeyError(f"{what}: no English name for {unknown}")
    df = df.assign(**{c: _pe._translate(df[c], _pe._english_value, k) for c, k in kinds.items() if c in df})
    return df.rename(columns=names)


# --- Data ------------------------------------------------------------------------------------------------------


def read_layer(folder: Path = EN_LAYER) -> LogisticsData:
    """The published layer: only the tables a network measurement reads (`TABLES`)."""
    return LogisticsData({name: pd.read_parquet(Path(folder) / f"{name}.parquet") for name in TABLES}, read_seed())


_translated: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]] = {}  # table → the last frames and their twins, both ways
_KEPT = 4


def _kept(name: str, df: pd.DataFrame, translate: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
    """The translation of a frame; the last few of each table are kept, since the arms measure the same frames."""
    kept = _translated.setdefault(name, [])
    for source, twin in kept:
        if source is df:
            return twin
    kept.insert(0, (df, translate(df)))
    del kept[_KEPT:]
    return kept[0][1]


def engine_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """An English table in the engine's form."""
    tr = _TABLES[name]
    return _kept(f"to {tr}", df, lambda x: _in_turkish(x, _pe._columns(tr), _KINDS.get(tr, {}), name))


def english_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """A table of the engine in English."""
    tr = _TABLES[name]
    return _kept(f"from {tr}", df, lambda x: _in_english(x, _pe._columns(tr), _KINDS.get(tr, {}), name))


def _engine_data(data: LogisticsData) -> _measure.LojistikVeri:
    return _measure.LojistikVeri({_TABLES[name]: engine_table(name, df) for name, df in data.tables.items() if name in _TABLES}, data.seed)


def engine_plan(plan: pd.DataFrame) -> pd.DataFrame:
    """An English route plan in the engine's form."""
    return _in_turkish(plan, _FRAMES_PLAN, _FRAME_KINDS["plan"], "plan")


_FRAMES_PLAN = {c: e for (t, c), e in _pe._G.columns.items() if t == _re._PLAN_TABLE}


# --- Lumoda's rule, assignment, tariffs --------------------------------------------------------------------------

Rule = Callable[..., pd.DataFrame]  # (delivery, store, distance, store_receiving, days, source) → route plan


@contextmanager
def _threshold(km: float) -> Iterator[None]:
    before = _rules.PARSIYEL_ESIK_KM
    _rules.PARSIYEL_ESIK_KM = km
    try:
        yield
    finally:
        _rules.PARSIYEL_ESIK_KM = before


def lumoda_plan(delivery: pd.DataFrame, store: pd.DataFrame, distance: pd.DataFrame, store_receiving: pd.DataFrame, days: Sequence[pd.Timestamp] | None = None,
                source: str = DC, threshold_km: float = PART_LOAD_THRESHOLD_KM) -> pd.DataFrame:
    """Lumoda's route plan from `source`: one trip per city, stores in store order, a new vehicle when full; stores whose road km from the source exceeds
    `threshold_km` go by part load. `store`: `store_id`, `city`."""
    with _threshold(threshold_km):
        p = _LUMODA(engine_table("delivery", delivery), _in_turkish(store, _STORE, {"magaza_id": "store_id", "sehir": "city"}, "store"),
                    engine_table("distance", distance), engine_table("store_receiving", store_receiving), days, _turkish(source, "location"))
    return _in_english(p, _FRAMES_PLAN, _FRAME_KINDS["plan"], "plan")


_LUMODA = _route.lumoda_rota_plani  # the engine's own, whatever stands in its place


def fast_assignment(open_: Sequence[str], data: LogisticsData) -> pd.Series:
    """Store → facility, the engine's default: the one that delivers earliest, on a tie the one nearer by road."""
    return resolve_assignment(open_, None, data)


def resolve_assignment(open_: Sequence[str], given: Mapping[str, str] | None, data: LogisticsData) -> pd.Series:
    """Store → facility of every store: `given`, and the engine's default for a store it does not name."""
    t = data.tables
    tr = None if given is None else {_turkish(m, "store_id"): _turkish(f, "location") for m, f in given.items()}
    a = _network._atama([_turkish(x, "location") for x in open_], tr, *(engine_table(n, t[n]) for n in ("node", "distance", "candidate_facility")))
    return pd.Series([_pe._english_value(x, "location") for x in a], index=[_pe._english_value(m, "store_id") for m in a.index], name="facility_id", dtype=object)


def target_days(assignment: pd.Series, data: LogisticsData) -> pd.Series:
    """Store → days from dispatch to the promised day, from the facility the store is assigned to."""
    t = data.tables
    air = engine_table("distance", t["distance"]).set_index(["kaynak", "hedef"]).hava_km
    days = _network._hedef_gun(np.array([_turkish(x, "location") for x in assignment], object), np.array([_turkish(x, "store_id") for x in assignment.index], object),
                               engine_table("candidate_facility", t["candidate_facility"]).set_index("tesis_id"), air)
    return pd.Series(days, index=assignment.index, name="target_days")


def facility_node(facility: str) -> str:
    """The node of a facility: today's DC is `DC`, a candidate has its own id."""
    return DC if facility == GEBZE else facility


def part_load_cost(pallets: np.ndarray, km: np.ndarray, tariff: pd.DataFrame) -> np.ndarray:
    """TRY of part loads: pallets × the price of the distance band."""
    return _transport.parsiyel_tl(pallets, km, engine_table("part_load_tariff", tariff))


def driving_time(minutes: np.ndarray, driver_rules: pd.DataFrame) -> np.ndarray:
    """Minutes on the road with the compulsory breaks and rests."""
    return _route.surus_suresi(minutes, engine_table("driver_rules", driver_rules))


def cartonise(volume_dm3: np.ndarray, weight_kg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cartons, pallets) by Lumoda's rule."""
    return _physical.lumoda_kolile(volume_dm3, weight_kg)


# --- Measurement ---------------------------------------------------------------------------------------------


@dataclass
class NetworkMeasurement:
    """The engine's network measurement (`AgOlcumu`) in English."""
    facilities: pd.DataFrame  # per open facility: cost and flow
    deliveries: pd.DataFrame  # per delivery: facility, target and actual day
    linehaul: pd.DataFrame    # per facility and day (cross-dock) or week (DC): artics
    route: RouteMeasurement   # the last leg of all facilities together
    summary: dict


def _route_in_english(o: _route.RotaOlcumu) -> RouteMeasurement:
    frames = (_in_english(getattr(o, f), _FRAMES[f], _FRAME_KINDS[f], f) for f in ("sefer", "durak", "parsiyel"))
    return RouteMeasurement(*frames, {_re.SUMMARY_KEYS[k]: v for k, v in o.ozet.items()})


@contextmanager
def _in_place(rule: Rule) -> Iterator[None]:
    """For the length of the block the network measurement plans with `rule`."""
    def plan(teslimat, magaza, mesafe, magaza_teslim, gunler=None, kaynak=_network.DEPO_DUGUM):
        return engine_plan(rule(english_table("delivery", teslimat), _in_english(magaza, _STORE, {"magaza_id": "store_id", "sehir": "city"}, "store"),
                                english_table("distance", mesafe), english_table("store_receiving", magaza_teslim), gunler, _pe._english_value(kaynak, "location")))
    before = _network.lumoda_rota_plani
    _network.lumoda_rota_plani = plan
    try:
        yield
    finally:
        _network.lumoda_rota_plani = before


def measure_network(open_: Sequence[str], data: LogisticsData, path: int, assignment: Mapping[str, str] | None, days, rule: Rule) -> NetworkMeasurement:
    """The network with the facilities `open_` on `path`, every last leg planned by `rule`. Path 0 is the published world."""
    tr = None if assignment is None else {_turkish(m, "store_id"): _turkish(f, "location") for m, f in assignment.items()}
    with _in_place(rule):
        o = _measure.ag_olc([_turkish(x, "location") for x in open_], _engine_data(data), int(path), tr, days)
    names = _LIBRARY["nd_engine_column"]
    summary = {_LIBRARY["nd_summary"][k]: v for k, v in o.ozet.items()}
    summary["open"] = [_pe._english_value(x, "location") for x in summary["open"]]
    return NetworkMeasurement(_in_english(o.tesis, names, _NETWORK_KINDS, "facilities"), _in_english(o.teslimat, names, _NETWORK_KINDS, "deliveries"),
                              _in_english(o.ana_hat, names, _NETWORK_KINDS, "linehaul"), _route_in_english(o.rota), summary)


def measure_routes(plan: pd.DataFrame, data: LogisticsData, path: int) -> RouteMeasurement:
    """A route plan measured on `path` (`olc.rota_olc`)."""
    return _route_in_english(_measure.rota_olc(engine_plan(plan), _engine_data(data), int(path)))


def engine_summary_name(name_tr: str) -> str:
    """The English name of a key of the network summary."""
    return _LIBRARY["nd_summary"][name_tr]


# --- For the toy world of the tests ------------------------------------------------------------------------


def toy_tables(store: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The layer's own tables of vehicles, tariffs and facilities, with the nodes and distances of `store`
    (`store_id, city, region, latitude, longitude`)."""
    store = _in_turkish(store, {"magaza_id": "store_id", "sehir": "city", "bolge": "region", "enlem": "latitude", "boylam": "longitude"},
                        {"magaza_id": "store_id", "sehir": "city", "bolge": "region"}, "store")
    t = {"arac_tipi": _transport.arac_tipi_tablosu(), "filo": _transport.filo_tablosu(), "surucu_kurali": _transport.surucu_kurali_tablosu(),
         "parsiyel_tarife": _transport.parsiyel_tarife_tablosu(), "aday_tesis": _network.aday_tesis_tablosu()}
    t["dugum"] = _transport.dugum_tablosu(store, t["aday_tesis"])
    t["mesafe"] = _transport.mesafe_uret(t["dugum"])
    t["ana_hat_tarifesi"] = _network.ana_hat_tarifesi_uret(t["mesafe"], t["arac_tipi"])
    return {en: _in_english(t[tr], _pe._columns(tr), _KINDS.get(tr, {}), en) for en, tr in _TABLES.items() if tr in t}


def transit_days(straight_km: np.ndarray) -> np.ndarray:
    return _transport.transit_gun(straight_km)


__all__ = ["CROSS_DOCK", "DC", "EN_LAYER", "FACILITY_LIFE_YEARS", "GEBZE", "HIRE_PREMIUM", "LAYER_SEED", "LINEHAUL_VEHICLE", "LogisticsData",
           "MEASUREMENT_MODULES", "NetworkMeasurement", "PART_LOAD", "PART_LOAD_THRESHOLD_KM", "RouteMeasurement", "Rule", "TABLES", "TRANSIT_THRESHOLDS_KM",
           "VEHICLE_PALLETS", "cartonise", "data_identity", "driving_time", "engine_plan", "engine_table", "english_table", "facility_node", "fast_assignment",
           "lumoda_plan", "measure_network", "measure_routes", "part_load_cost", "read_layer", "resolve_assignment", "target_days"]
