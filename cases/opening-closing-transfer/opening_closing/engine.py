"""The one door of this case to the generator's sales simulation (`perakende_veri.v4`).

The simulation speaks Turkish. This module hands it English policies and gives its answer back under English names; no number
changes on the way. The world, the view of a decision morning, the transfer requests and Lumoda's own rules come from Initial
allocation's English engine (`initial_allocation.engine`), which already translates them through the glossary. What this case adds:

    World            the distances between stores and from the DC
    simulate         a run with the given policies, cut at `n_days`
    thin             the five tables a run keeps, under English names, in small types
    closing          what is on the shelves, at the DC and on the road when the run stops
    lumoda           Lumoda's own rule for a hook; `fresh_lumoda` a new instance of the three stateful ones
    wait_until       the next store-to-store journey takes at least so many days (`delivery`)
    frozen, changed  a decision morning kept as it was, or with some of its fields replaced (tests and side calculations)

No other module of the package imports the generator.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import perakende_veri.v4 as _v4
from initial_allocation import engine as ia
from perakende_veri.v4 import sabitler as _constants
from perakende_veri.v4.motor import dongu as _loop
from perakende_veri.v4.motor import simule_et as _simulate
from perakende_veri.v4.motor.durum import orantili_kes as _cut_in_proportion
from perakende_veri.v4.politika import LumodaElleTransfer as _ManualTransfer
from perakende_veri.v4.politika import LumodaMarkdown as _Markdown
from perakende_veri.v4.politika import LumodaRPT as _RPT
from perakende_veri.v4.politika import Politikalar as _Policies
from perakende_veri.v4.politika import lumoda_acilis as _opening
from perakende_veri.v4.politika import lumoda_kapanis as _closure
from perakende_veri.v4.politika import lumoda_replenishment as _replenishment
from perakende_veri.v4.takvim import gun_indisi as _day_index

FULL, SMALL = "full", "small"                       # the published world and the small one of the tests
V4_ROOT = Path(_v4.__file__).resolve().parent
END = _constants.BITIS                              # the last day of the published data

View = ia.View
Transfers = ia.Transfers

# the hooks this case injects or replays: English name → the engine's
HOOKS = {"opening": "acilis", "closure": "kapanis", "replenishment": "replenishment", "rpt": "rpt", "markdown": "markdown",
         "manual_transfer": "elle_transfer"}
_LUMODA = {"opening": _opening, "closure": _closure, "replenishment": _replenishment}
_STATEFUL = {"rpt": _RPT, "markdown": _Markdown, "manual_transfer": _ManualTransfer}

# the tables a run keeps: English name → (the engine's name, its columns → English)
TABLES = {
    "sales": ("satis", {"gun": "day", "hucre": "cell", "adet": "units", "tutar": "revenue"}),
    "substitute_sales": ("ikame_satis", {"gun": "day", "hucre": "cell", "adet": "units"}),
    "hidden_loss": ("gizli_kayip", {"gun": "day", "hucre": "cell", "adet": "units"}),
    "shipments": ("sevkiyat", {"gun": "day", "varis_gun": "arrival_day", "kaynak": "source", "hedef": "destination", "sku": "sku",
                               "adet": "units", "tip": "kind"}),
    "stock": ("stok", {"gun": "day", "hucre": "cell", "adet": "units", "stoklu_gun": "in_stock_days"}),
}
# the engine's shipment types → English; `baslangic` (the stock a run starts with) is the engine's own and is not in the published data
_SHIPMENT_KIND = {**ia._G.domains["shipment_type"], "baslangic": "opening_stock"}


class World(ia.World):
    """Initial allocation's English world, with the distances the transfer decisions read: `distance_km` [store, store] and
    `dc_distance_km` [store]."""

    def __init__(self, native):
        super().__init__(native)
        self.distance_km = native.mesafe_km
        self.dc_distance_km = native.depo_mesafe_km


@functools.lru_cache(maxsize=1)
def world(scale: str = FULL) -> World:
    if scale not in ia.SCALES:
        raise ValueError(f"the scale must be one of {sorted(ia.SCALES)}: {scale!r}")
    return World(ia._v4_build_world(ia.SCALES[scale]))


def day_index(date) -> int:
    """The number of a date in the simulation's calendar (0 = the first day of the warm-up)."""
    return _day_index(date)


def season_exit(season: str) -> int:
    """The day a season's goods leave the mainline stores."""
    return _day_index(_constants.SEZONLAR[season]["cikis"])


def lumoda(name: str):
    """Lumoda's own rule for the hook, callable with the English view."""
    return ia._Native(_LUMODA[name])


def fresh_lumoda(name: str):
    """A new instance of one of Lumoda's stateful rules (`rpt`, `markdown`, `manual_transfer`), callable with the English view."""
    return ia._Native(_STATEFUL[name]())


def cut_in_proportion(request: np.ndarray, cell_sku: np.ndarray, available: np.ndarray) -> np.ndarray:
    """The engine's own cut: where the DC cannot meet the requests for a SKU, every cell gets its proportional share."""
    return _cut_in_proportion(request, cell_sku, available)


def simulate(w: World, policies: Mapping[str, Callable], n_days: int, demand_seed: int | None, record_demand: bool = False) -> dict:
    """`n_days` days of the chain with the given policies (`HOOKS` names; a hook not given is Lumoda's). Returns the engine's raw
    output; read it with `thin`, `closing` and `demand`."""
    hooks = {HOOKS[name]: ia._Hook(p, w) for name, p in policies.items()}
    return _simulate(w.native, _Policies(**hooks), gun_sayisi=n_days, kayit_talep=record_demand, talep_tohumu=demand_seed)


def thin(raw: Mapping) -> dict[str, pd.DataFrame]:
    """The kept tables under English names, in small types: whole numbers int32, revenue float, the shipment kind a category."""
    out = {}
    for name, (native, columns) in TABLES.items():
        d = raw[native][list(columns)]
        frame = {}
        for tr, en in columns.items():
            if en == "kind":
                s = d[tr].astype("category")
                frame[en] = s.cat.rename_categories([_SHIPMENT_KIND[x] for x in s.cat.categories])
            else:
                frame[en] = d[tr].astype(float if en == "revenue" else np.int32)
        out[name] = pd.DataFrame(frame)
    return out


def closing(raw: Mapping) -> tuple[np.ndarray, np.ndarray]:
    """([cell] on the shelf + on the road to it, [SKU] at the DC + on the road to it) when the run stops."""
    last = raw["son_durum"]
    return last["magaza_stok"] + last["yolda_hucre"], last["depo"] + last["yolda_depo"]


def demand(raw: Mapping) -> np.ndarray:
    """[day, cell] the true demand of a run made with `record_demand` (hidden: measurement only)."""
    return raw["talep"]


def road_days_from_dc(w: World) -> np.ndarray:
    """[store] days on the road from the DC."""
    return _loop.yolda_gun(w.dc_distance_km, depo=True)


def wait_until(w: World, m: int, wait: int) -> None:
    """The engine's next store-to-store journey takes at least `wait` days; after that one call the engine is as it was. The call
    must be the one for the opening transfer of store `m`, or it raises."""
    original, km_m = _loop.yolda_gun, w.distance_km[:, m]

    def once(km, depo=True):
        _loop.yolda_gun = original
        if depo or not np.isin(km, km_m).all():
            raise RuntimeError("the wait did not meet the opening transfer")
        return np.maximum(original(km, depo=False), wait)

    _loop.yolda_gun = once


def journey_rule() -> Callable:
    """The engine's current road-days function (for tests: it must be the original again after a wait)."""
    return _loop.yolda_gun


def restore_journey_rule(rule: Callable) -> None:
    _loop.yolda_gun = rule


def frozen(view: View) -> View:
    """A copy of a decision morning that stays as it was when the engine moves on."""
    raw = view.raw
    fields = {f.name: getattr(raw, f.name) for f in dataclasses.fields(raw)}
    return View(type(raw)(**{a: (v if v is raw.dunya else copy.deepcopy(v)) for a, v in fields.items()}), view.world)


def changed(view: View, **fields) -> View:
    """The same decision morning with the given fields (English names) replaced."""
    return View(dataclasses.replace(view.raw, **{ia._VIEW_TR[a]: v for a, v in fields.items()}), view.world)
