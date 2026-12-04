r"""The Turkish side of the SMALL-world parity (run with the Turkish case's venv, never this repo's).

The Turkish case's whole pipeline on the generator's SMALL world (`Olcek.KUCUK`: 20 physical
stores and the online store, 15% of the options, the published seed and calendar), in one
process, with the Turkish code exactly as it is:

    world     `dunya_kur(KUCUK)` → `simule_et(kayit_talep=True)` → `yayimla`: the 18 published
              tables, written as the generator publishes them (`disa_aktar.yaz`: Parquet, and a
              DuckDB built from the frames, so ids stay ENUMs) minus the CSVs; the referee
              (hakem) tables of the same run (`karsilanmayan_tablosu`, `ikame_alinan_tablosu`)
    prep      `hazirla.main` (daily table, multipliers, Simple loss in the window)
    demo      `senaryolar.uret` (16 cells × 2 methods; greedy and the MIP with CBC) and
              `getiri.uret` (the profit dial); written to OUT, never to the Turkish site
    report    `rapor.main --hikaye <scene>`; the scene is the reference plans' block that both
              greedy and the MIP move with the highest greedy `w` (ties: option, receiver,
              donor as text), because the owner's scene of the full run is not in this world
    plans     every plan of `cells.py` from the plan cache by its Turkish key, and every MIP
              model as CBC receives it (`writeMPS(rename=1)`)

    C:\Claude\perakendeanalitigi\vakalar\blok-transfer\.venv\Scripts\python tests\parity\small_tr.py OUT

(run from the Turkish case directory `vakalar\blok-transfer`; nothing is installed into the
Turkish venv and nothing in the Turkish repository is written: every output goes to OUT.)
`small_en.py` is its English twin; `tests/test_parity_small.py` runs both and compares.
"""

import contextlib
import ctypes
import io
import json
import os
import shutil
import sys
import time
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
WORLD = OUT / "world"
DB = WORLD / "perakende.duckdb"
os.environ["PERAKENDE_V4_DB"] = str(DB)        # before any import reads the default path
HERE = Path(__file__).resolve().parent
CASE = Path.cwd()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CASE))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402

import cells  # noqa: E402


def peak_mb() -> float:
    """This process's peak working set (Windows), MB."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20, 1)


def world() -> None:
    """The SMALL world's published tables (Parquet + DuckDB) and its referee tables."""
    from perakende_analitik import hakem
    from perakende_veri.v4 import sabitler
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.uret import yayimla

    dunya = dunya_kur(Olcek.KUCUK, tohum=sabitler.TOHUM)
    ham = simule_et(dunya, operasyon_tohumu=sabitler.TOHUM, kayit_talep=True)
    kars = hakem.karsilanmayan_tablosu(dunya, ham)
    ikame = hakem.ikame_alinan_tablosu(dunya, ham)
    del ham["talep"]
    tablolar = yayimla(dunya, ham)
    del ham
    (WORLD / "parquet").mkdir(parents=True, exist_ok=True)
    for ad, df in tablolar.items():               # disa_aktar.yaz without the CSVs
        df.to_parquet(WORLD / "parquet" / f"{ad}.parquet", index=False)
    DB.unlink(missing_ok=True)
    con = duckdb.connect(str(DB))
    try:
        for ad, df in tablolar.items():
            con.register("gecici", df)
            con.execute(f"CREATE TABLE {ad} AS SELECT * FROM gecici")
            con.unregister("gecici")
    finally:
        con.close()
    con = duckdb.connect(str(DB), read_only=True)
    try:
        dogrulama = hakem.dogrula({a: tablolar[a] for a in ("satis", "stok", "sevkiyat")}, con)
    finally:
        con.close()
    if not all(dogrulama.values()):
        raise RuntimeError(f"hakem dogrulamasi tutmadi: {dogrulama}")
    h = WORLD / "hakem"
    h.mkdir(parents=True, exist_ok=True)
    kars.to_parquet(h / "karsilanmayan.parquet", index=False, compression="zstd")
    ikame.to_parquet(h / "ikame_alinan.parquet", index=False, compression="zstd")
    meta = {"tohum": int(dunya.tohum), "dogrulama": dogrulama,
            "satir_sayilari": {"karsilanmayan": len(kars), "ikame_alinan": len(ikame)},
            "toplamlar": {s: int(kars[s].to_numpy().sum(dtype=np.int64))
                          for s in ("talep", "kendi_satis", "karsilanmayan", "ikameye_giden",
                                    "kalici_kayip")}}
    (h / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def scene(greedy, mip) -> str:
    """OPTION:ALICI:VERICI of the block both plans move with the highest greedy w."""
    g = greedy.astype({"verici": str, "alici": str, "option_id": str})
    m = mip.astype({"verici": str, "alici": str, "option_id": str})
    both = g.merge(m[["verici", "alici", "option_id"]], on=["verici", "alici", "option_id"])
    if not len(both):
        raise RuntimeError("greedy ve MIP ortak blok tasimiyor; sahne secilemez")
    best = min(zip(both.w, both.option_id, both.alici, both.verici),
               key=lambda r: (-float(r[0]), r[1], r[2], r[3]))
    return f"{best[1]}:{best[2]}:{best[3]}"


def main() -> None:
    timing = {}
    t = time.perf_counter()
    world()
    timing["world"] = round(time.perf_counter() - t, 1)

    import getiri
    import rapor
    import senaryolar
    from blok_transfer import degerlendirme, hazirla
    from blok_transfer.cekirdek import adaylar, terazi, veri
    from blok_transfer.cekirdek.parametreler import Parametreler
    from blok_transfer.cozuculer import mip

    cikti = OUT / "cikti"
    onbellek = cikti / "planlar"
    t = time.perf_counter()
    hazirla.main(["--cikti", str(cikti), "--db", str(DB)])
    timing["prep"] = round(time.perf_counter() - t, 1)

    con = veri.baglan(DB)
    karar = veri.karar_ani(con)
    kayip = hazirla.oku_kayip(cikti, con, karar, senaryolar.OLCUM_HAFTA)
    t = time.perf_counter()
    icerik = senaryolar.uret(con, karar, kayip, onbellek=onbellek)
    icerik["olu_adimlar"] = senaryolar.olu_adimlar(icerik["sonuclar"], icerik["parametreler"])
    senaryolar.yaz(icerik, OUT / "blok-transfer.json")
    timing["scenarios"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    olculen = senaryolar.referans_olcum(con, karar, kayip)
    senaryolar.yaz(getiri.uret(con, karar, olculen), OUT / "transfer-getirisi.json")
    timing["profit"] = round(time.perf_counter() - t, 1)

    p = Parametreler()
    greedy, _ = degerlendirme.boru_hatti(con, karar, p, "greedy", onbellek=onbellek)
    mip_plan, _ = degerlendirme.boru_hatti(con, karar, p, "mip", onbellek=onbellek)
    sahne = scene(greedy.hareketler, mip_plan.hareketler)
    con.close()

    t = time.perf_counter()
    rapor.CIKTI, rapor.ONBELLEK = cikti, onbellek
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = rapor.main(["--hakem", str(WORLD / "hakem"), "--db", str(DB), "--hikaye", sahne])
    if code != 0:
        sys.exit(f"rapor: exit code {code}")
    (OUT / "rapor.txt").write_text(buf.getvalue(), encoding="utf-8")
    timing["report"] = round(time.perf_counter() - t, 1)

    # every cached plan by its Turkish key, and every MIP model as CBC receives it
    con = veri.baglan(DB)
    veri.gorunumler(con, karar)
    (OUT / "plans").mkdir(exist_ok=True)
    (OUT / "mps").mkdir(exist_ok=True)
    index = {}
    for floor, cap, method, value in cells.cells():
        label = cells.label(floor, cap, method, value)
        q = replace(Parametreler(), verici_cover_esigi=float(floor), alici_cover_tavani=float(cap))
        key = degerlendirme.onbellek_anahtari(con, karar, q, method, cells.VALUE_TR[value])
        meta, moves = onbellek / f"{key}.json", onbellek / f"{key}.parquet"
        entry = {"key": key, "found": meta.exists() and moves.exists()}
        if entry["found"]:
            entry.update(json.loads(meta.read_text(encoding="utf-8")))
            shutil.copyfile(moves, OUT / "plans" / f"{cells.file_name(label)}.parquet")
        index[label] = entry
        if method == "mip":
            veri.gorunumler(con, karar)
            df = terazi.agirliklandir(adaylar.uret(con, karar, q), q, deger=cells.VALUE_TR[value])
            kapasite = adaylar.kapasite_boslugu(con, karar, tepe_hafta=q.tepe_hafta)
            model, _, _ = mip.kur(df, kapasite, q)
            model.writeMPS(str(OUT / "mps" / f"{cells.file_name(label)}.mps"), rename=1)
    con.close()
    index["_decision_date"] = karar.isoformat()
    index["_scene"] = sahne
    (OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "done.json").write_text(json.dumps({"seconds": timing, "peak_mb": peak_mb()}),
                                   encoding="utf-8")
    print(json.dumps({"seconds": timing, "peak_mb": peak_mb()}))


if __name__ == "__main__":
    main()
