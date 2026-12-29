"""The case's door to the simulation: it runs the buy multipliers per category through the v4 chain (cached).

A category's multiplier is applied as it is to every option in it. The generator first builds the initial buy and the delivery
deviations with Lumoda's own, then scales the units: the luck of delivery, the supplier, the ticket price and the repeat-order rule
are the same in every arm. The supplier's season capacity limits an increase.

The simulation speaks Turkish. This is the only module of the package that imports the generator (`perakende_veri`); it takes
multipliers by English option id, and gives the summary of a run and the hidden demand back under English names. No number changes
on the way.
"""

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
from perakende_veri.v4.dunya import dunya_kur as _build_world
from perakende_veri.v4.kampanya import fiyat_carpani as _price_multiplier
from perakende_veri.v4.motor import simule_et as _simulate
from perakende_veri.v4.politika import Politikalar as _Policies
from perakende_veri.v4.takvim import gun_indisi as _day_index

from demand_forecast import constants as c

PACKAGE = Path(__file__).resolve().parent
RUNS = PACKAGE.parent / "output" / "runs"
SCALES = dict(ia.SCALES)                                    # "full": the published world; "small": the one of the tests
_TYPE = {en: tr for tr, en in ia._G.domains["order_type"].items()}   # English order type → the generator's


def demand_seed(path: int) -> int | None:
    return None if path == 0 else c.DEMAND_SEED_BASE + path


def _options(native) -> pd.DataFrame:
    """The generator's options under English names and labels (rows in the generator's order)."""
    return ia._english_frame("urun", native.optionlar, ia.OPTION_FIELDS)


@lru_cache(maxsize=1)
def _lumoda(scale: str = "full"):
    return _build_world(SCALES[scale])


@lru_cache(maxsize=1)
def code_digest() -> str:
    h = hashlib.sha256()
    root = Path(_v4.__file__).resolve().parent
    for p in [PACKAGE / "engine.py", *sorted(root.glob("*.py")), *sorted((root / "motor").glob("*.py"))]:
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def summary(native, raw: dict) -> pd.DataFrame:
    """Per option: net units sold, revenue and purchases (from 2023-01-01 to the end of the data)."""
    op = _options(native)
    O = len(op)
    start = _day_index(_constants.BASLANGIC)
    s, k = raw["satis"], raw["kalite"]
    s, k = s[s["gun"] >= start], k[k["gun"] >= start]
    so, ko = native.hucre_option[s["hucre"].to_numpy()], k["option"].to_numpy()
    total = lambda i, v: np.bincount(i, weights=np.asarray(v, dtype=float), minlength=O)
    early = s["gun"].to_numpy() < op["markdown_day"].to_numpy()[so]
    return pd.DataFrame({
        "option_id": op["option_id"], "season": op["season_code"], "subcategory": op["subcategory"], "cost": op["cost_price"], "ticket": op["list_price"],
        "revenue": total(so, s["tutar"]), "sold": total(so, s["adet"]), "sold_full_price": total(so[early], s["adet"].to_numpy()[early]),
        "initial": total(ko, k["adet"] * (k["tip"] == _TYPE["initial"])), "repeat": total(ko, k["adet"] * (k["tip"] == _TYPE["repeat"])), "bought": total(ko, k["adet"]),
    })


def native_multiplier(multiplier: dict[str, float], scale: str = "full") -> dict[str, float]:
    """The multipliers by the generator's own option ids."""
    lum = _lumoda(scale)
    native = dict(zip(_options(lum)["option_id"], lum.optionlar["option_id"]))
    return {native[o]: v for o, v in multiplier.items()}


def run(name: str, multiplier: dict[str, float] | None, path: int, root: Path | None = None, scale: str = "full") -> pd.DataFrame:
    """`multiplier`: option_id → the multiplier of the initial buy; None = Lumoda."""
    trace = json.dumps({k: repr(float(v)) for k, v in sorted((multiplier or {}).items())})
    a = hashlib.sha256(json.dumps([trace, path, scale, code_digest(), np.__version__]).encode()).hexdigest()[:16]
    place = Path(RUNS if root is None else root) / f"{name}_p{path}_{a}.parquet"
    if not place.exists():
        t0 = time.perf_counter()
        w = _build_world(SCALES[scale], ilk_alim_carpani=native_multiplier(multiplier, scale) if multiplier else None)
        d = summary(w, _simulate(w, _Policies(), talep_tohumu=demand_seed(path)))
        place.parent.mkdir(parents=True, exist_ok=True)
        temporary = place.with_suffix(f".{os.getpid()}.tmp")
        d.to_parquet(temporary, index=False)
        temporary.replace(place)
        print(f"p{path} {name:<16} {time.perf_counter() - t0:5.0f} s", flush=True)
    return pd.read_parquet(place)


def hidden_demand(scale: str = "full") -> pd.DataFrame:
    """Per seasonal option, the true expected demand in the full-price period (the generator's hidden record).

    `true_demand`: at that day's promotion price (this is what sales are compared with); `ticket`: had everything always sold at
    the ticket price; `plan`: the demand in Lumoda's plan."""
    w = _lumoda(scale)
    o = _options(w)
    ho, hm, eps = w.hucre_option, w.hucre_magaza, np.asarray(w.esneklik_hucre, float)
    launch, markdown, seasonal = (o[k].to_numpy() for k in ("launch_day", "markdown_day", "seasonal"))
    ticket, true = np.zeros(len(o)), np.zeros(len(o))
    # The data is cut at its end: the last day of the AW25 window (2026-01-01) is not counted, about 0.3 points in the season
    # that is outside the verdict
    for g in range(max(0, int(launch[seasonal.astype(bool)].min())), w.gun_sayisi):
        a = (launch <= g) & (g < markdown) & seasonal.astype(bool)
        if not a.any():
            continue
        i = np.flatnonzero(a[ho])
        lam, k = np.asarray(w.lam.gun(g)[i], float), w.kampanya_takvimi(g)[hm[i], ho[i]]
        ticket += np.bincount(ho[i], lam, len(o))
        true += np.bincount(ho[i], lam * np.where(k > 0, _price_multiplier(k, eps[i]), 1.0), len(o))
    po = w.plan_ozeti.gunluk.sum(axis=1)
    pk = np.vstack([np.zeros(len(o)), po.cumsum(axis=0)])
    last, i = len(pk) - 1, np.arange(len(o))
    plan = pk[np.clip(markdown, 0, last).astype(int), i] - pk[np.clip(launch, 0, last).astype(int), i]
    d = pd.DataFrame({"option_id": o["option_id"], "season": o["season_code"], "subcategory": o["subcategory"], "true_demand": true, "ticket": ticket, "plan": plan})
    return d[seasonal.astype(bool)]
