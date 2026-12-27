"""The SMALL world of the parity tests (20 stores and the online channel), built once per session.

The generator builds the retail layer and the CRM layer at its SMALL scale with its own seeds. The published tables this case reads
are written in Turkish (`tr/crm`, `tr/retail`) and relabelled through the glossary (`en/crm`, `en/retail`), as `data/` does for the
full world. The referee is then extracted twice from one run of the CRM simulation: by the Turkish edition's `hakem_uret` and by this
case's `referee_build`.
"""

from __future__ import annotations

import time
from pathlib import Path

CRM_TABLES = ("fis", "musteri")
RETAIL_TABLES = ("satis", "urun", "magaza")


def build(root: Path, log=print) -> dict:
    from perakende_veri.v4 import sabitler as a_constants
    from perakende_veri.v4.crm import dongu, girdi as inputs_module, uret as crm_build
    from perakende_veri.v4.crm.sabitler import CRM_TOHUM
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.uret import tablolari_uret
    from retail_lab_data.relabel import relabel

    import musteri_terk.hakem_uret as tr_referee
    from customer_churn import referee_build

    t0 = time.perf_counter()
    tables, world, raw = tablolari_uret(Olcek.KUCUK, donus_ham=True, tohum=a_constants.TOHUM)
    for name in RETAIL_TABLES:
        (root / "tr" / "retail").mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(root / "tr" / "retail" / f"{name}.parquet", index=False)
    del tables
    inputs = inputs_module.girdi_hamdan(world, raw)
    log(f"retail layer {time.perf_counter() - t0:.0f} s")
    crm = dongu.crm_simule_et(inputs, CRM_TOHUM)
    log(f"CRM simulation {time.perf_counter() - t0:.0f} s")
    from perakende_veri.v4.crm import yorum
    from retail_lab_data.build_tr import TURKISH_REPO, review_library
    library = review_library(TURKISH_REPO)
    kept = crm_build.kutuphane_yukle
    crm_build.kutuphane_yukle = lambda: yorum.kutuphane_yukle(library)
    try:
        published, _ = crm_build.uret_girdiden(inputs, CRM_TOHUM, crm=crm)
    finally:
        crm_build.kutuphane_yukle = kept
    for name in CRM_TABLES:
        (root / "tr" / "crm").mkdir(parents=True, exist_ok=True)
        published[name].to_parquet(root / "tr" / "crm" / f"{name}.parquet", index=False)
    del published
    log(f"published tables {time.perf_counter() - t0:.0f} s")
    for layer in ("retail", "crm"):
        relabel(layer, root / "tr" / layer, root / "en")

    # one simulation, two extractions
    kept_inputs, kept_run, kept_target = inputs_module.girdi_kur, dongu.crm_simule_et, tr_referee.HAKEM
    inputs_module.girdi_kur = lambda scale=None: inputs
    dongu.crm_simule_et = lambda *a, **k: crm
    try:
        tr_referee.HAKEM = root / "tr" / "referee"
        tr_referee.main()
        referee_build.main(target=root / "en" / "referee")
    finally:
        inputs_module.girdi_kur, dongu.crm_simule_et, tr_referee.HAKEM = kept_inputs, kept_run, kept_target
    log(f"referee {time.perf_counter() - t0:.0f} s")
    return {"tr": root / "tr", "en": root / "en"}


if __name__ == "__main__":
    import sys
    sys.path.append(sys.argv[2])
    print(build(Path(sys.argv[1])))
