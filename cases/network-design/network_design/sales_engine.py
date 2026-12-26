"""The one door of this case to the generator's sales simulation (`perakende_veri.v4`), and the two copies of its loop.

The simulation speaks Turkish; this module hands it English requests and gives its answer back in English (`World`, `Run`). No number
changes on the way.

The engine cannot measure two journeys, an unannounced delay and a delivery longer than three days, and it cannot replay orders. For
these its source (`v4.motor.dongu`) is copied inside the process and at most three of its lines are changed; the policies stay the
engine's own.

- **Unannounced delay** (`late`): the goods leave on their usual day and arrive late without the store being told. A longer delivery
  time does not measure this: the engine knows a long road and sends the launch goods early. The arrival of the initial allocation and
  of the replenishment from the DC to a store slips. The other flows stay on time: the first goods of a new store (opening transfer),
  goods from the DC to an outlet, transfers between stores and returns from a store to the DC.
- **Known extra days** (`extra`): the road from the DC is longer and everybody knows it. The engine reads the road from the distance
  and gives at most 3 days; a store behind a cross-dock may need 4. The days are added where the road is read, so every flow moves,
  as with the engine's own long road: launch goods and the opening transfer leave early, returns arrive late.
- **Replayed orders** (`orders`): the rule of continuous supply is not called; the given orders are placed on their own days.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from perakende_veri.v4 import sabitler as _constants
from perakende_veri.v4.dunya import Dunya, dunya_kur
from perakende_veri.v4.dunya import yolda_gun as _days_on_road
from perakende_veri.v4.magaza import Olcek as _Scale
from perakende_veri.v4.motor import dongu as _loop
from perakende_veri.v4.motor import simule_et as _simulate
from perakende_veri.v4.takvim import gun_indisi as _day_index
from warehouse_picking.engine import _english_value

START = _constants.BASLANGIC                             # the first day of the published period
WARM_UP_START = _constants.ISINMA_BASLANGIC              # the simulation starts here
CORRECTION_DAYS = _constants.SUREKLI_DUZELTME_GUN        # the days of sales the rule of continuous supply looks back on
FULL, SMALL = "full", "small"                            # the scales: the published world and the small one of the tests
_SCALES = {FULL: _Scale.TAM, SMALL: _Scale.KUCUK}

# the modules of the generator that decide a sales run: digested by the runner
SIMULATION_PACKAGES = ("perakende_veri.v4", "perakende_veri.v4.motor")
PUBLISHING_MODULES = ("uret", "kirlet", "tablolar", "crm")  # publishing steps: they do not change the simulation

SOURCE = Path(_loop.__file__)
ARRIVAL_LINE = "varis = d + y_m[m]"                          # `depodan_hucrelere`: day of dispatch + days on the road
ROAD_LINE = "y_m = yolda_gun(w.depo_mesafe_km, depo=True)"   # the road from the DC per store, read by every flow
SUPPLY_LINE = "surekli_tedarik(w, z, d, sezonluk, L_o, moq_o, ted, option_skulari, siparis_ekle)"  # the call of the rule

# the fields of a continuous order: Turkish → English
ORDER_FIELDS = {"option": "option", "siparis_gun": "order_day", "planlanan_gun": "planned_day", "gerceklesen_gun": "actual_day",
                "skular": "products", "adetler": "quantities", "tedarikci": "supplier"}
CONTINUOUS = "continuous"
_CONTINUOUS = "surekli"


def day_index(date) -> int:
    """The number of a date in the simulation's calendar (0 = `WARM_UP_START`)."""
    return _day_index(date)


def road_days(km: np.ndarray) -> np.ndarray:
    """Days on the road from the DC to a store."""
    return _days_on_road(km)


@dataclasses.dataclass(frozen=True, eq=False)
class World:
    """The simulated world: what the case reads of it, in English."""

    native: Dunya
    store_id: tuple[str, ...]
    is_online: np.ndarray       # [store] the online channel
    dc_km: np.ndarray           # [store] from the DC in Gebze
    n_days: int
    cell_store: np.ndarray      # [cell] a cell is a product in a store
    cell_product: np.ndarray
    cell_option: np.ndarray
    cell_online: np.ndarray
    cell_unit_cost: np.ndarray  # [cell] purchase price
    product_option: np.ndarray
    option_id: tuple[str, ...]
    is_seasonal: np.ndarray     # [option]


@functools.lru_cache(maxsize=1)
def world(scale: str = FULL) -> World:
    """Stays in memory as long as the worker lives: building it takes close to 40 seconds."""
    w = dunya_kur(_SCALES[scale])
    return World(w, tuple(_english_value(x, "store_id") for x in w.magazalar.magaza_id), (w.magazalar.tip == "Online").to_numpy(), w.depo_mesafe_km,
                 w.gun_sayisi, w.hucre_magaza, w.hucre_sku, w.hucre_option, w.hucre_online,
                 w.urunler["alis_fiyati"].to_numpy(dtype=float)[w.hucre_sku], w.sku_option,
                 tuple(_english_value(x, "option_id") for x in w.optionlar.option_id), w.optionlar["sezonluk"].to_numpy(dtype=bool))


@dataclasses.dataclass(frozen=True, eq=False)
class Run:
    """The raw output of a simulation; the frames the case reads, with English columns. `-1` is the DC in `source` and `destination`."""

    native: Mapping

    def _frame(self, name: str, **columns: str) -> pd.DataFrame:
        return self.native[name][list(columns.values())].rename(columns={tr: en for en, tr in columns.items()})

    @property
    def sales(self) -> pd.DataFrame:
        """Returns are negative rows."""
        return self._frame("satis", day="gun", cell="hucre", units="adet", revenue="tutar")

    @property
    def lost(self) -> pd.DataFrame:
        """Demand that was not met."""
        return self._frame("gizli_kayip", day="gun", cell="hucre", units="adet")

    @property
    def shipments(self) -> pd.DataFrame:
        return self._frame("sevkiyat", day="gun", source="kaynak", destination="hedef", product="sku", units="adet")

    def continuous_orders(self) -> list[dict]:
        """The run's continuous orders, in the order they were placed. The fields added on receipt (quality, serial number) are left
        out."""
        def plain(x):
            return x.tolist() if isinstance(x, np.ndarray) else int(x)
        return [{"type": CONTINUOUS, **{en: plain(x[tr]) for tr, en in ORDER_FIELDS.items()}} for x in self.native["siparis"] if x["tip"] == _CONTINUOUS]

    def fingerprint(self) -> dict[str, str]:
        """Table -> digest of its content (row order, columns and types included); the orders and the closing state too. The names are
        the engine's: they only say which table differs."""
        def digest(parts) -> str:
            h = hashlib.sha256()
            for name, x in parts:
                x = np.asarray(x)
                h.update(f"{name} {x.dtype} {x.shape}".encode())
                h.update("\0".join(map(str, x)).encode() if x.dtype == object else np.ascontiguousarray(x).tobytes())
            return h.hexdigest()[:16]
        raw = self.native
        out = {name: digest((c, x[c].to_numpy()) for c in x.columns) for name, x in raw.items() if isinstance(x, pd.DataFrame)}
        return out | {"orders": digest((k, np.asarray(v)) for x in raw["siparis"] for k, v in x.items()), "closing": digest(raw["son_durum"].items())}

    def conservation_gap(self, w: World) -> np.ndarray:
        """Per product: sound goods received at the DC − (net sales + what is left in stores, at the DC and on the road). Must be zero for
        every product."""
        raw, gap = self.native, np.zeros(len(w.product_option), dtype=np.int64)
        for x in raw["siparis"]:
            if x["gerceklesen_gun"] < raw["gun_sayisi"]:  # received
                gap[x["skular"]] += x["adetler"] - x["hatali"]
        d, t = raw["son_durum"], raw["satis"]
        np.subtract.at(gap, w.cell_product[t["hucre"].to_numpy()], t["adet"].to_numpy())
        np.subtract.at(gap, w.cell_product, d["magaza_stok"] + d["yolda_hucre"])
        return gap - d["depo"] - d["yolda_depo"]


@functools.lru_cache(maxsize=2)
def _copy(replay: bool) -> Callable:
    """The engine's loop with the days per store (`late`, `extra`); with `replay` also with the orders in the place of the rule."""
    text = SOURCE.read_text(encoding="utf-8")
    lines = [(ARRIVAL_LINE, f"{ARRIVAL_LINE} + LATE[m]"), (ROAD_LINE, f"{ROAD_LINE} + EXTRA")]
    for line, new in lines + [(SUPPLY_LINE, "SUPPLY(z, d, siparis_ekle)")] * replay:
        if text.count(line) != 1:
            raise RuntimeError(f"{line!r} is expected exactly once in the engine, it is there {text.count(line)} times: the engine has changed")
        text = text.replace(line, new)
    code = compile(text, f"{SOURCE.name} ({'same goods' if replay else 'with delay'})", "exec")

    def simulate(w: Dunya, late: np.ndarray, extra: np.ndarray, supply: Callable | None, **settings) -> dict:
        names = {"__name__": f"{_loop.__name__}_copy", "__package__": _loop.__package__, "LATE": late, "EXTRA": extra, "SUPPLY": supply}
        exec(code, names)
        return names["simule_et"](w, **settings)
    return simulate


def _check_days(n: int, *days: np.ndarray) -> None:
    if any(x.shape != (n,) or x.dtype.kind != "i" or (x < 0).any() for x in days):
        raise ValueError("the delay and the extra days must be one whole number per store, not below zero")


def simulate(w: World, dc_km: np.ndarray, n_days: int, demand_seed: int | None, late: np.ndarray | None = None, extra: np.ndarray | None = None) -> Run:
    """`n_days` days of Lumoda with the stores `dc_km` from the DC. The engine itself runs; its copy only when a store has a `late` or an
    `extra` day."""
    native, settings = dataclasses.replace(w.native, depo_mesafe_km=dc_km), {"gun_sayisi": n_days, "talep_tohumu": demand_seed}
    late, extra = (np.zeros(len(w.store_id), dtype=np.int64) if x is None else np.asarray(x) for x in (late, extra))
    _check_days(len(w.store_id), late, extra)
    if late.any() or extra.any():
        return Run(_copy(False)(native, late, extra, None, **settings))
    return Run(_simulate(native, **settings))


def replay(w: World, dc_km: np.ndarray, n_days: int, demand_seed: int | None, late: np.ndarray, extra: np.ndarray, orders: Sequence[Mapping]) -> Run:
    """`simulate`, with `orders` (`Run.continuous_orders` of another run) in the place of the rule of continuous supply."""
    waiting: dict[int, list[Mapping]] = {}
    for x in orders:
        waiting.setdefault(x["order_day"], []).append(x)

    def supply(z, d, add_order) -> None:
        for x in waiting.pop(d, ()):
            add_order({"tip": _CONTINUOUS, **{tr: np.array(x[en], dtype=np.int64) if en in ("products", "quantities") else x[en]
                                              for tr, en in ORDER_FIELDS.items()}})
            z.surekli_sayisi[x["option"]] += 1

    _check_days(len(w.store_id), late, extra)
    raw = _copy(True)(dataclasses.replace(w.native, depo_mesafe_km=dc_km), late, extra, supply, gun_sayisi=n_days, talep_tohumu=demand_seed)
    if waiting:
        raise RuntimeError(f"{sum(map(len, waiting.values()))} continuous orders were not replayed, the first day is {min(waiting)}")
    return Run(raw)
