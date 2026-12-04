r"""The Turkish side of the SMALL-world parity (run with the Turkish venv, never with this repo's).

The same slice as `small_en.py` (its note lists the steps), with the Turkish case
`vakalar/replenishment` (package `replenishment`, `rapor.py`, `rapor_b.py`, `senaryolar.py`):
preparation, calibration, the grid's equivalence block + the demo block's rule arms + the
sweep, paths 0 and 1, the equality check, the story, `rapor_b.hazirla` and every section of
`rapor.py`. Written to OUT: the case's `cikti/` and `small.json` (per run the digest of every
log and of the shipment table, the report sections, the stage times, the peak memory).

    cd C:\Claude\perakendeanalitigi\vakalar\replenishment
    set PYTHONIOENCODING=utf-8
    .venv\Scripts\python <this repo>\cases\warehouse-to-store\tests\parity\small_tr.py OUT

The Turkish venv has the Turkish case installed (editable); nothing is installed into it and
the Turkish `cikti/` is not touched (the run cache and outputs go to OUT).
"""

import contextlib
import functools
import hashlib
import io
import json
import sys
import time
import traceback
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CASE = Path.cwd()                                 # the Turkish case directory
sys.path.insert(0, str(CASE))                     # rapor.py, rapor_b.py, senaryolar.py

CAL_LAST = date(2025, 1, 6)
SCALE = "kucuk"


def frame_digest(df: pd.DataFrame) -> dict:
    """`small_en.frame_digest`, the same code."""
    h = hashlib.sha256()
    uniques, kinds = {}, []
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            codes, u = pd.factorize(s.astype(object), sort=False, use_na_sentinel=True)
            a, kind = codes.astype(np.int64), "s"
            uniques[c] = [str(x) for x in u]
        elif pd.api.types.is_datetime64_any_dtype(s.dtype):
            a, kind = s.to_numpy("datetime64[ns]").view(np.int64), "M"
        elif pd.api.types.is_bool_dtype(s.dtype):
            a, kind = s.to_numpy().astype(np.int64), "b"
        elif pd.api.types.is_integer_dtype(s.dtype):
            a, kind = s.to_numpy().astype(np.int64), "i"
        else:
            a, kind = s.to_numpy(dtype=np.float64), "f"
            a = np.where(np.isnan(a), np.nan, a)
        kinds.append(kind)
        h.update(kind.encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return {"rows": int(len(df)), "columns": [str(c) for c in df.columns], "kinds": kinds, "uniques": uniques,
            "digest": h.hexdigest()}


def run_digests(k) -> dict:
    out = {f"log:{name}": frame_digest(df.reset_index(drop=True)) for name, df in sorted(k.kayitlar.items())}
    out["table:shipment"] = frame_digest(k.tablo("sevkiyat"))
    return out


class Clock:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.stages = {}

    def __call__(self, stage: str) -> None:
        t = time.perf_counter()
        self.stages[stage] = round(t - self.t0, 1)
        self.t0 = t
        print(f"[{stage}] {self.stages[stage]} s", flush=True)


def main(work: str) -> None:
    import rapor
    import rapor_b
    import senaryolar

    from replenishment import hikaye_sec, kalibrasyon, kaynak, motor, oyun, yollar

    work = Path(work)
    out = work / "cikti"
    (work / "done.json").unlink(missing_ok=True)
    clock = Clock()
    ortam = oyun.Ortam(olcek=SCALE, onbellek=work / "kosular", cikti=out, ilerleme=False)
    w = motor.dunya(SCALE)
    gun0 = pd.Timestamp(w.takvim["tarih"].iloc[0])

    # 1. Hazırlık
    H = oyun.hazirlik(0, ortam)
    H.carpanlar()
    clock("preparation")

    # 2. Kalibrasyon
    con = oyun.baglan(H.db, ortam)
    try:
        tavan = kalibrasyon.referans_tavan(con)
    finally:
        con.close()
    kos_fn = oyun.kalibrasyon_kosucusu(olcek=SCALE, onbellek=ortam.onbellek,
                                       gun_sayisi=int((pd.Timestamp(CAL_LAST) - gun0).days) + 1, ilerleme=None)
    kal = kalibrasyon.kalibre_et(kos_fn, tavan)
    kalibrasyon.yaz(kal, out / "kalibrasyon.json")
    clock("calibration")

    # 3. Izgara: eşdeğerlik, demo bloğunun kural kolları, tarama, kıtlık kararı
    oyun.kos_hepsi("esdegerlik", ortam, kal, tut=False)
    oyun_yolu = out / "oyun.json"
    kayit = oyun._json_oku(oyun_yolu)
    durum = {"alim": 1.0}
    for s in oyun._sirala([s for s in oyun.IZGARA["demo"] if s.kol == "kural"]):
        if s.alim != durum["alim"]:
            motor.dunya.cache_clear()
            durum["alim"] = s.alim
        k, e = oyun.kos_bir(s, H, kal, ortam, kayit["kosular"].get(s.ad))
        kayit["kosular"][s.ad] = {"grup": "demo", **e}
        oyun._json_yaz(oyun_yolu, kayit)
        del k
    motor.dunya.cache_clear()
    oyun.kos_hepsi("tarama", ortam, kal, tut=False)
    kayit = oyun._json_oku(oyun_yolu)
    kayit["kitlik"] = oyun.kitlik_karari(kayit["kosular"])
    oyun._json_yaz(oyun_yolu, kayit)
    clock("grid")

    # 4. Yollar 0 ve 1
    yollar.kos(2, ortam, kal)
    clock("paths")

    # 5. Eşitlik denetimi
    oyun.esitlik_denetimi(ortam, H=oyun.hazirlik(0, ortam))
    clock("equality")

    # 6. Hikâye
    oyun.hikaye_girdisi_yaz(ortam, kal)
    sec = hikaye_sec.sec_ozellikten

    def merdiven_ilki(f, zorla=None):
        ilk = sec(f, None)["ilk"]
        return sec(f, (str(ilk["option_id"]), str(ilk["urun_id"])))

    hikaye_sec.sec_ozellikten = merdiven_ilki
    with contextlib.redirect_stdout(io.StringIO()):
        hikaye_sec.main(["--girdi", str(out / "hikaye_girdi"), "--oyun", str(oyun_yolu), "--db", str(H.db),
                         "--cikti", str(out / "hikaye.json")])
    hikaye_sec.sec_ozellikten = sec
    clock("story")

    # 7. Rapor
    baglan = kaynak.baglan
    kaynak.baglan = lambda yol=None: baglan(yol or H.db)
    rapor_b.eksen_kur = lambda: _eksen(rapor_b, motor, kaynak)
    rapor_b.Onbellek = functools.partial(rapor_b.Onbellek, dizin=ortam.onbellek)
    uret = senaryolar.uret
    senaryolar.uret = lambda *_, **__: None
    try:
        v = rapor_b.hazirla(out)
    finally:
        senaryolar.uret = uret
    bolumler, denetimler = [], []
    for ad, f in rapor.BOLUMLER:
        tampon, n0 = io.StringIO(), len(denetimler)
        try:
            with contextlib.redirect_stdout(tampon):
                f(v, denetimler)
            hata = None
        except Exception as e:  # noqa: BLE001
            hata = f"{type(e).__name__}: {e}"
            if not isinstance(e, (KeyError, AttributeError, TypeError, AssertionError, RuntimeError)):
                hata += "\n" + traceback.format_exc(limit=3)
        bolumler.append({"ad": ad, "hata": hata, "metin": tampon.getvalue(),
                         "denetimler": [bool(ok) for _, ok in denetimler[n0:]]})
    clock("report")

    # 8. Her koşunun kayıt ve sevkiyat özetleri
    kosular = {}
    ob = rapor_b.Onbellek(kayit["kosular"])
    for ad in kayit["kosular"]:
        kosular[ad] = run_digests(ob.ac(ad))
    y = oyun._json_oku(out / "yollar.json")
    for yol, yv in y["yollar"].items():
        if int(yol) == 0:
            continue
        o = rapor_b.Onbellek({f"y{yol}_{a}": {"anahtar": e["anahtar"]} for a, e in yv["kosular"].items()})
        for a in yv["kosular"]:
            kosular[f"y{yol}_{a}"] = run_digests(o.ac(f"y{yol}_{a}"))
    clock("digests")

    sonuc = {"kosular": kosular, "rapor": bolumler, "asamalar": clock.stages,
             "tepe_bellek_gb": motor._tepe_bellek_gb()}
    (work / "small.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "done.json").write_text(json.dumps({"stages": clock.stages}), encoding="utf-8")
    print(f"written: {work / 'small.json'}  ({sum(clock.stages.values()):.0f} s, peak "
          f"{sonuc['tepe_bellek_gb']} GB)", flush=True)


def _eksen(rapor_b, motor, kaynak):
    w = motor.dunya(SCALE, 1.0)
    return rapor_b.Eksen(w=w, h=kaynak.harita_kur(w), idx=rapor_b._HucreIndisi(kaynak.hucre_anahtari(w)),
                         gun0=rapor_b._ts(w.takvim["tarih"].iloc[0]))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1])
