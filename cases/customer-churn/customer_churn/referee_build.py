"""The referee: extracts the CRM generator's hidden record once (`output/referee/`).

    python -m customer_churn.referee_build

The published tables do not say who has really left. With the same seed the generator builds the same customers again; only the
columns this case's referee looks at are kept here. The online list, review and delivery steps are not run (they are not needed and
they double the memory). The ids are given by the rule of the generator's `crm.tablolar.hazirla`: the visible customers, in the order
of the population. `customer_churn.referee.verify` checks that the output equals the published receipts row by row.

This module is the case's one door to the generator (`perakende_veri`); the hidden names are put in English here. The methods read
neither this module nor its output (`tests/test_leakage.py`).
"""

from __future__ import annotations

import gc
import sys
import time

import numpy as np
import pandas as pd

from .constants import REFEREE

#: The generator's customer archetypes (hidden; not in the published glossary).
ARCHETYPE = {"trend_avcisi": "trend_hunter", "indirim_avcisi": "bargain_hunter", "klasik_temelci": "classic_basics",
             "aile_alisverisci": "family_shopper", "premium_sadik": "premium_loyal", "online_tutkunu": "online_devotee",
             "gelip_gecen": "passer_by"}


def main(scale=None, target=None) -> None:
    from perakende_veri.v4.crm.dongu import crm_simule_et
    from perakende_veri.v4.crm.girdi import girdi_kur
    from perakende_veri.v4.crm.sabitler import ARKETIPLER, CRM_TOHUM
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.tablolar import pencere
    from retail_lab_data.glossary import load

    glossary = load()
    target = REFEREE if target is None else target
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    target.mkdir(parents=True, exist_ok=True)
    inputs = girdi_kur(Olcek.TAM if scale is None else scale)
    gc.collect()
    print(f"A ready {time.perf_counter() - t0:.0f} s", flush=True)

    def progress(d, population, record):
        if d % 60 == 0:
            print(f"day {d}/{inputs.D} customers {population.K:,} receipts {record.fis_sayisi:,} {time.perf_counter() - t0:.0f} s", flush=True)

    crm = crm_simule_et(inputs, CRM_TOHUM, ilerleme=progress)
    n, t = crm.nufus, crm.tetik
    t.uzat(n.K)
    _, last = pencere()
    visible = n.gorunur_mu & (n.gorunur_gun <= last)
    no = np.where(visible, np.cumsum(visible), 0).astype(np.int32)      # C%07d; 0 = never visible
    stores = np.array([glossary.id("store_id", m) for m in np.asarray(inputs.dunya.magazalar["magaza_id"]).astype(str)])
    pd.DataFrame({
        "no": no,
        "archetype": np.array([ARCHETYPE[a] for a in ARKETIPLER])[n.arketip],
        "home_store": stores[n.ev_magaza],
        "card_probability": n.kart_olasiligi.astype(np.float32),
        "visit_rate": n.ziyaret_hizi.astype(np.float32),
        "churn_p": n.terk_p.astype(np.float32),
        "churn_day": n.terk_gun.astype(np.int32),
        "home_closed": t.ev_kapandi.copy(),
        "home_moved": t.ev_gecti.copy(),
    }).to_parquet(target / "customer.parquet", index=False)
    f = crm.kayit._parca["fis"]
    take = lambda k: np.concatenate([p[k] for p in f])
    customer = take("musteri")
    pd.DataFrame({
        "customer": customer.astype(np.int32), "no": no[customer], "day": take("gun"), "store": take("magaza"), "channel": take("kanal"),
        "type": take("tip"), "card": crm.kart,
    }).to_parquet(target / "receipt.parquet", index=False)
    b = crm.kayit.tablo("bos_ziyaret")
    pd.DataFrame({"customer": b["musteri"].astype(np.int32), "day": b["gun"], "units": b["adet"]}).to_parquet(
        target / "empty_visit.parquet", index=False)
    print(f"done {time.perf_counter() - t0:.0f} s; customers {n.K:,}, receipts {len(customer):,}", flush=True)


if __name__ == "__main__":
    main()
