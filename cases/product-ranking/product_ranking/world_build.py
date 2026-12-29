"""Extracts the online world once (`output/world.pkl`): the inputs of the generator's click engine, day by day.

    python -m product_ranking.world_build

The published CRM data was produced with Lumoda's ranking. To see how many clicks another ranking would get, the same engine
(`perakende_veri.v4.crm.online`, not changed) is run again with the same sales. What is kept here: the daily online sales, the number
of receipts, the stock, the markdown and the selling window (what the published data knows) and the parts of the hidden interest and
the weights of the customer archetypes.

The ranking methods do not read this file (`tests/test_methods.py`); only `engine` does. `engine.verify` checks that the output
rebuilds the published list table row by row.

This module and `engine` are the case's doors to the generator. The record is kept under this case's names: the option ids and the
list names as the published tables write them, the keys in English (`engine.PREPARED`, `KEYS`). The generator's own list names stay
inside `prepared`, because its engine looks its lists up by them.
"""

from __future__ import annotations

import gc
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import constants as c
from .engine import PREPARED

#: The record's keys: this case's name → the generator's (the Turkish edition's `dunya.pkl`).
KEYS = {"prepared": "hz", "option_id": "option_id", "archetype_weights": "w_a", "promotion": "kampanya", "published_window": "pencere",
        "seed": "tohum", "click_constant": "sabit"}


def english(native: dict) -> dict:
    """The record under this case's names. No number is touched."""
    from retail_lab_data.glossary import load

    g = load()
    out = {en: native[tr] for en, tr in KEYS.items() if tr in native}
    out["prepared"] = {en: native["hz"][tr] for en, tr in PREPARED.items()}
    out["option_id"] = np.array([g.id("option_id", x) for x in native["option_id"]])
    out["lists"] = tuple(g.value("online_liste_gunluk", "liste", x) for x in native["hz"]["listeler"])
    return out


def main(scale=None, target: Path | None = None) -> None:
    from perakende_veri.v4.crm import online as o
    from perakende_veri.v4.crm.dongu import crm_simule_et
    from perakende_veri.v4.crm.girdi import girdi_kur
    from perakende_veri.v4.crm.sabitler import CRM_TOHUM
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.tablolar import pencere

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if os.environ.get("OMP_NUM_THREADS"):       # a limited run shifted the population in its last digit; the published clicks were not met
        raise SystemExit("OMP_NUM_THREADS is set: the hidden record would not equal the published one; unset it and run again")
    target = c.OUTPUT if target is None else target
    t0 = time.perf_counter()
    target.mkdir(parents=True, exist_ok=True)
    inputs = girdi_kur(Olcek.TAM if scale is None else scale)
    gc.collect()
    print(f"A ready {time.perf_counter() - t0:.0f} s", flush=True)

    def progress(d, population, record):
        if d % 120 == 0:
            print(f"day {d}/{inputs.D} {time.perf_counter() - t0:.0f} s", flush=True)

    crm = crm_simule_et(inputs, CRM_TOHUM, ilerleme=progress)
    hz = o._hazirla(inputs, crm, set())
    first, last = pencere()
    last = min(last, crm.D - 1)
    world, population = inputs.dunya, crm.nufus
    online = population.magaza.onl
    weights = {g: o.arketip_agirligi(population, g) for g in range(first, last + 1, 7)}
    promotion = np.stack([np.broadcast_to(np.asarray(world.kampanya_takvimi(d))[online], (hz.O,)) for d in range(last + 1)])
    native = {
        "hz": {k: getattr(hz, k) for k in PREPARED.values()},
        "option_id": np.asarray(world.optionlar["option_id"]).astype(str),
        "w_a": weights, "kampanya": promotion.astype(float), "pencere": (first, last), "tohum": CRM_TOHUM,
    }
    native["sabit"] = o.tiklama_sabiti(hz, world, population, range(first, last + 1), lambda d: weights[first + ((d - first) // 7) * 7])
    with open(target / "world.pkl", "wb") as f:
        pickle.dump(english(native), f, protocol=5)
    print(f"done {time.perf_counter() - t0:.0f} s; constant {native['sabit']:.5f}, options {hz.O}, days {first}-{last}", flush=True)


if __name__ == "__main__":
    main()
