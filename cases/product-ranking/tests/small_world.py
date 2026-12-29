"""The SMALL world of the parity tests (20 stores and the online channel), built once per session.

The generator builds the retail layer and the CRM layer at its SMALL scale with its own seeds. The published tables this case reads
are written in Turkish (`tr/crm`, `tr/retail`) and relabelled through the glossary (`en/crm`, `en/retail`), as `data/` does for the
full world. The hidden world record is then extracted twice from one run of the CRM simulation: by the Turkish edition's `dunya_uret`
(into the folder its constants name, `SIRALAMA_CIKTI`) and by this case's `world_build` (into `en/output`).

A folder that already holds the finished world is taken as it is (`LUMODA_PR_PARITY_WORK` keeps one between sessions).
"""

from __future__ import annotations

import time
from pathlib import Path

CRM_TABLES = ("online_liste_gunluk", "online_olay", "fis_satir")
RETAIL_TABLES = ("urun", "depo_stok")
DONE = "small_world.done"


def folders(root: Path) -> dict:
    return {"tr": root / "tr", "en": root / "en", "tr_output": root / "tr" / "output", "en_output": root / "en" / "output"}


def build(root: Path, log=print) -> dict:
    """Both editions' tables and world records under `root`. The Turkish case must already be told its folders (see `conftest.small`)."""
    out = folders(root)
    if (root / DONE).exists():
        return out
    from perakende_veri.v4 import sabitler as a_constants
    from perakende_veri.v4.crm import dongu, girdi as inputs_module, uret as crm_build, yorum
    from perakende_veri.v4.crm.sabitler import CRM_TOHUM
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.uret import tablolari_uret
    from retail_lab_data.build_tr import TURKISH_REPO, review_library
    from retail_lab_data.relabel import relabel

    import urun_siralama.dunya_uret as tr_world
    from product_ranking import world_build

    assert tr_world.CIKTI == out["tr_output"], f"the Turkish case writes to {tr_world.CIKTI}, not to the SMALL world"
    t0 = time.perf_counter()
    tables, world, raw = tablolari_uret(Olcek.KUCUK, donus_ham=True, tohum=a_constants.TOHUM)
    (root / "tr" / "retail").mkdir(parents=True, exist_ok=True)
    for name in RETAIL_TABLES:
        tables[name].to_parquet(root / "tr" / "retail" / f"{name}.parquet", index=False)
    del tables
    inputs = inputs_module.girdi_hamdan(world, raw)
    log(f"retail layer {time.perf_counter() - t0:.0f} s")
    crm = dongu.crm_simule_et(inputs, CRM_TOHUM)
    log(f"CRM simulation {time.perf_counter() - t0:.0f} s")
    library = review_library(TURKISH_REPO)
    kept = crm_build.kutuphane_yukle
    crm_build.kutuphane_yukle = lambda: yorum.kutuphane_yukle(library)
    try:
        published, _ = crm_build.uret_girdiden(inputs, CRM_TOHUM, crm=crm)
    finally:
        crm_build.kutuphane_yukle = kept
    (root / "tr" / "crm").mkdir(parents=True, exist_ok=True)
    for name in CRM_TABLES:
        published[name].to_parquet(root / "tr" / "crm" / f"{name}.parquet", index=False)
    del published
    log(f"published tables {time.perf_counter() - t0:.0f} s")
    for layer in ("retail", "crm"):
        relabel(layer, root / "tr" / layer, root / "en")

    # one simulation, two extractions
    kept_inputs, kept_run = inputs_module.girdi_kur, dongu.crm_simule_et
    inputs_module.girdi_kur = lambda scale=None: inputs
    dongu.crm_simule_et = lambda *a, **k: crm
    try:
        tr_world.main()
        world_build.main(target=out["en_output"])
    finally:
        inputs_module.girdi_kur, dongu.crm_simule_et = kept_inputs, kept_run
    log(f"world records {time.perf_counter() - t0:.0f} s")
    (root / DONE).write_text("built\n", encoding="utf-8")
    return out
