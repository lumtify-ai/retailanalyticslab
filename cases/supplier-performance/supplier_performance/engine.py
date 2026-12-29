"""The case's door to the simulation: it runs one supplier assignment through the v4 chain.

    w = world(assignment, path)            # assignment: [O] supplier row index; None = Lumoda's
    d = run("total", assignment, path)     # per option: revenue, purchases, defective units, repeat orders (cached)

Only the supplier of a decision option (`decision_options`) can change. Three things are held fixed between arms:

1. The luck of delivery and quality. The generator draws the deviations of all options in turn from one stream; when one option's
   origin changes, everyone after it is drawn again. Here the luck of each decision option is a uniform number tied to (path, option),
   and the supplier's distribution turns that number into days. The other options carry the deviations of Lumoda's world.
2. The list price. Lumoda's rule is cost price × a multiplier; a cheaper cost price would lower the ticket too. The ticket is the
   one in Lumoda's world.
3. The stream of customers (`demand_seed`).

The simulation speaks Turkish. This is the only module of the package that imports the generator (`perakende_veri`); it gives the
world back under English names (Initial allocation's English `World`, plus what this case reads: the supplier of every option, the
hidden supplier profile, the initial orders) and takes English rules for the repeat order. No number changes on the way.
"""

import dataclasses
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import perakende_veri.v4 as _v4
from initial_allocation import engine as ia
from perakende_veri.v4 import sabitler as _constants
from perakende_veri.v4.dunya import RPT_SAPMA_SAYISI as REPEAT_DEVIATIONS
from perakende_veri.v4.dunya import dunya_kur as _build_world
from perakende_veri.v4.motor import simule_et as _simulate
from perakende_veri.v4.plan import en_buyuk_kalan as _largest_remainder
from perakende_veri.v4.plan import talep_tahmini as _plan_forecast
from perakende_veri.v4.politika import LumodaRPT as _RPT
from perakende_veri.v4.politika import Politikalar as _Policies
from perakende_veri.v4.takvim import gun_indisi as _day_index
from perakende_veri.v4.tedarik import teslim_sapmasi as _delivery_deviation
from retail_lab_data.glossary import MissingEnglish
from scipy.stats import beta, binom

from supplier_performance import constants as c

PACKAGE = Path(__file__).resolve().parent
RUNS = PACKAGE.parent / "output" / "runs"
SCALES = dict(ia.SCALES)                                    # "full": the published world; "small": the one of the tests

SPECIALIST_COST_MULTIPLIER = _constants.UZMANLIK_MALIYET_CARPANI
SPECIALIST_DEFECT_MULTIPLIER = _constants.UZMANLIK_HATALI_CARPANI

# the generator's hidden supplier profile and the fields of an initial order: the engine's name → English
HIDDEN_FIELDS = {"tedarikci_id": "supplier_id", "mense": "origin", "gecikme_parametre_t": "delay_parameter",
                 "gecikme_beklenen_gun": "expected_delay_days", "hatali_orani": "defect_rate", "maliyet_carpani": "cost_multiplier",
                 "kapasite_sezon_adet": "season_capacity_units"}
ORDER_FIELDS = {**ia.ORDER_FIELDS, "gerceklesen_gun": "actual_day", "hatali": "defective", "numune": "sample_size"}
_ORIGIN = ia._G.domains["origin"]                           # the generator's origin → English
_TYPE = {en: tr for tr, en in ia._G.domains["order_type"].items()}   # English order type → the generator's


def _hidden(native) -> pd.DataFrame:
    g = native.gizli_tedarikci
    if set(g.columns) != set(HIDDEN_FIELDS):
        raise MissingEnglish(f"hidden supplier fields without English: {sorted(set(g.columns) ^ set(HIDDEN_FIELDS))}")
    return pd.DataFrame({en: ia._translate("tedarikci", tr, g[tr]) if ("tedarikci", tr) in ia._G.value_columns else g[tr]
                         for tr, en in HIDDEN_FIELDS.items()}, index=g.index)


class World(ia.World):
    """Initial allocation's English world, with what the supplier decision reads: `supplier_index` [option] (a row of `suppliers`),
    `hidden_suppliers` (the generator's hidden profile: the referee's alone), `continuous_deviation` and `initial_orders`."""

    def __init__(self, native):
        super().__init__(native)
        self.supplier_index = native.tedarikci_idx
        self.hidden_suppliers = _hidden(native)
        self.continuous_deviation = native.sapma_surekli

    @property
    def initial_orders(self) -> list[dict]:
        """The initial orders under English field names (`ORDER_FIELDS`)."""
        return [{ORDER_FIELDS[k]: (ia.ORDER_KINDS[v] if k == "tip" else v) for k, v in x.items()} for x in self.native.ilk_siparisler]


def demand_seed(path: int) -> int | None:
    return None if path == 0 else c.DEMAND_SEED_BASE + path


def decision_day() -> int:
    return _day_index(pd.Timestamp(c.DECISION_DATE))


@lru_cache(maxsize=1)
def lumoda_world(scale: str = "full") -> World:
    return World(_build_world(SCALES[scale]))


def decision_options(w: World) -> np.ndarray:
    """[O] bool: the seasonal options whose order is placed after the decision day even with the longest initial lead time."""
    o = w.options
    longest = int(w.suppliers["initial_order_weeks"].max())
    ordered = o["launch_day"].to_numpy() - _constants.PLANLANAN_TESLIM_ONCE_GUN - 7 * longest
    return o["seasonal"].to_numpy(dtype=bool) & (ordered >= decision_day())


def deviation(hidden: pd.DataFrame, sup: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The distribution of the generator's delivery deviation, driven by the uniform `u` [n, k] (days)."""
    origin = hidden["origin"].to_numpy()[sup]
    par = hidden["delay_parameter"].to_numpy()[sup][:, None]
    g = _constants.YERLI_GURULTU_MAKS_GUN
    raw = np.rint(par + np.floor(u * (2 * g + 1)) - g)
    low, high = np.empty((len(sup), 1)), np.empty((len(sup), 1))
    for name, m in _constants.MENSE_V4.items():
        i = origin == _ORIGIN[name]
        low[i], high[i] = m["sapma_min"], m["sapma_maks"]
        if _ORIGIN[name] != "Domestic" and i.any():
            raw[i] = np.rint(par[i] * m["sapma_maks"] * beta.ppf(u[i], *_constants.SAPMA_BETA))
    return np.clip(raw, low, high).astype(np.int64)


def generator_deviation(rng, w: World, sup: np.ndarray, n: int) -> np.ndarray:
    """The generator's own draw of delivery deviations (for the test that compares the two distributions)."""
    return _delivery_deviation(rng, w.native.gizli_tedarikci, sup, n)


def world(assignment: np.ndarray | None, path: int, scale: str = "full") -> World:
    lum = lumoda_world(scale)
    decision = decision_options(lum)
    if assignment is None:
        native = lum.native
    else:
        assignment = np.asarray(assignment, dtype=np.int64)
        if not np.array_equal(assignment[~decision], lum.supplier_index[~decision]):
            raise ValueError("the supplier of an option outside the decision cannot change")
        native = _build_world(SCALES[scale], tedarikci_secimi=lambda *_: assignment)
    O, g, sup = len(native.optionlar), native.gizli_tedarikci, native.tedarikci_idx
    R = REPEAT_DEVIATIONS
    u = np.random.default_rng([c.DELIVERY_SEED, path]).random((O, R + 2))
    s = np.zeros((O, R + 1), dtype=np.int64)
    s[decision] = deviation(_hidden(native), sup[decision], u[decision][:, : R + 1])
    repeat = lum.native.sapma_rpt.copy()
    repeat[decision] = s[decision, 1:]

    field = native.optionlar["alt_kategori"].map(_constants.ALT_KATEGORI_ALAN).to_numpy()
    match = field == native.tedarikciler["uzmanlik"].to_numpy()[sup]
    rate = g["hatali_orani"].to_numpy()[sup] * np.where(match, _constants.UZMANLIK_HATALI_CARPANI, 1.0)
    old = {x["option"]: x for x in lum.native.ilk_siparisler}
    orders = []
    for x in native.ilk_siparisler:
        o = x["option"]
        if not decision[o]:
            if not np.array_equal(x["adetler"], old[o]["adetler"]):
                raise RuntimeError("the initial buy of an option outside the decision changed")
            orders.append(old[o])
            continue
        n = int(x["adetler"].sum())
        sample = min(n, _constants.NUMUNE_TABAN + n // _constants.NUMUNE_BOLEN)
        bad = n * int(binom.ppf(u[o, R + 1], sample, rate[o])) // sample
        orders.append({**x, "gerceklesen_gun": x["planlanan_gun"] + int(s[o, 0]), "numune": sample,
                       "hatali": _largest_remainder(bad, x["adetler"])})

    products, options = native.urunler.copy(), native.optionlar.copy()
    products["liste_fiyati"] = lum.native.urunler["liste_fiyati"].to_numpy()
    options["liste_fiyati"] = lum.native.optionlar["liste_fiyati"].to_numpy()
    return World(dataclasses.replace(native, urunler=products, optionlar=options, ilk_siparisler=orders,
                                     sapma_rpt=repeat, sapma_surekli=lum.native.sapma_surekli))


@lru_cache(maxsize=1)
def code_digest() -> str:
    h = hashlib.sha256()
    v4 = Path(_v4.__file__).resolve().parent
    for p in [PACKAGE / "engine.py", PACKAGE / "constants.py"] + sorted(v4.glob("*.py")) + sorted((v4 / "motor").glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def lumoda_repeat():
    """A new instance of Lumoda's own repeat-order rule, callable with the English view."""
    return ia._Native(_RPT())


class NoFarRepeat:
    """Lumoda's repeat-order rule; no repeat order for the decision options made in the Far East."""

    def __init__(self, w: World):
        far = (w.suppliers["origin"] == "Far East").to_numpy()[w.supplier_index]
        self.closed, self.lumoda = far & decision_options(w), lumoda_repeat()

    def __call__(self, view) -> dict:
        return {o: a for o, a in self.lumoda(view).items() if not self.closed[o]}


def simulate(w: World, repeat, path: int) -> dict:
    """The chain with the given repeat-order rule (None: Lumoda's own) on the path's stream of customers; the engine's raw output."""
    policies = _Policies() if repeat is None else _Policies(rpt=ia._Hook(repeat, w))
    return _simulate(w.native, policies, talep_tohumu=demand_seed(path))


def plan_forecast(w: World) -> np.ndarray:
    """[O] the plan's demand per option (what the planner knows on the decision day)."""
    return np.asarray(_plan_forecast(w.native.plan_ozeti, w.native.optionlar))


def summary(w: World, raw: dict) -> pd.DataFrame:
    """Per option: sales and purchases over the whole window (from the first day of the published data to its end)."""
    O = len(w.options)
    s, k = raw["satis"], raw["kalite"]
    start = _day_index(_constants.BASLANGIC)
    s, k = s[s["gun"] >= start], k[k["gun"] >= start]
    so, ko = w.cell_option[s["hucre"].to_numpy()], k["option"].to_numpy()
    total = lambda i, v: np.bincount(i, weights=np.asarray(v, dtype=float), minlength=O)
    op = w.options
    early = s["gun"].to_numpy() < op["markdown_day"].to_numpy()[so]
    initial_delivery = np.full(O, -1, dtype=np.int64)
    first = k[k["tip"] == _TYPE["initial"]]
    initial_delivery[first["option"].to_numpy()] = first["gun"].to_numpy()
    repeat_delivery = np.full(O, -1, dtype=np.int64)
    r = k[k["tip"] == _TYPE["repeat"]]
    repeat_delivery[r["option"].to_numpy()] = r["gun"].to_numpy()
    return pd.DataFrame({
        "option_id": op["option_id"], "supplier": w.supplier_index, "cost": op["cost_price"], "list_price": op["list_price"],
        "revenue": total(so, s["tutar"]), "sold": total(so, s["adet"]),
        "revenue_full_price": total(so[early], s["tutar"].to_numpy()[early]),
        "sold_full_price": total(so[early], s["adet"].to_numpy()[early]),
        "bought_initial": total(ko, k["adet"] * (k["tip"] == _TYPE["initial"])), "bought_repeat": total(ko, k["adet"] * (k["tip"] == _TYPE["repeat"])),
        "bought": total(ko, k["adet"]), "defective": total(ko, k["hatali"]),
        "initial_delivery": initial_delivery, "repeat_delivery": repeat_delivery, "launch": op["launch_day"],
    })


def run(name: str, assignment: np.ndarray | None, path: int, far_repeat: bool = True, scale: str = "full",
        root: Path | None = None) -> pd.DataFrame:
    trace = hashlib.sha256(b"lumoda" if assignment is None else np.asarray(assignment, np.int64).tobytes()).hexdigest()
    a = hashlib.sha256(json.dumps([trace, path, far_repeat, scale, code_digest(), np.__version__]).encode()).hexdigest()[:16]
    place = Path(RUNS if root is None else root) / f"{name}_p{path}_{a}.parquet"
    if not place.exists():
        t0 = time.perf_counter()
        w = world(assignment, path, scale)
        d = summary(w, simulate(w, None if far_repeat else NoFarRepeat(w), path))
        place.parent.mkdir(parents=True, exist_ok=True)
        temporary = place.with_suffix(f".{os.getpid()}.tmp")
        d.to_parquet(temporary, index=False)
        temporary.replace(place)
        print(f"p{path} {name:<22} {time.perf_counter() - t0:5.0f} s", flush=True)
    return pd.read_parquet(place)
