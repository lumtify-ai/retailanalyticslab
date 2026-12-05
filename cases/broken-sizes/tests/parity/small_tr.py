r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case `vakalar/kiriklik` runs its pipeline on the generator's SMALL world (the README's "KÜÇÜK
ölçek"): the whole grid (47 runs: path 0 Lumoda + 4 arms × 2 seasons, the ablation's rule_28 × 2, paths 1–4
Lumoda + 4 arms × 2 seasons) with its plans, the measurement (`olc`: `oyun.json` with the forecast accuracy), the
story (the SMALL fallback level), the demo file and the report (`--kucuk`, always a draft). The analysis reads the
published FULL v4 and has no SMALL form: the Turkish FULL `cikti/analiz.json` is copied in, so the report's
analysis sections print too (`small_en.py` copies the English FULL `analysis.json` the same way; the two
analysis files are compared on their own in `tests/test_parity.py`). Written to OUT: the case's outputs
(`cikti/`: game record, plans, story, demo file, report) and `small.json` (per run the digest of every log; the
stage times and the peak memory). The run cache goes to OUT too and is deleted at the end (the digests are taken
first). `small_en.py` does the same with the English case; `tests/test_parity.py` (marker `parity`) compares the
two through the glossary.

    cd C:\Claude\perakendeanalitigi\vakalar\kiriklik
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kiriklik;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\ortak;<a folder with PuLP 3.3.2 only>
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\broken-sizes\tests\parity\small_tr.py ^
        C:\Claude\retailanalyticslab\cases\broken-sizes\output\parity\small_tr

(The Turkish venv `vakalar/replenishment/.venv` has the library versions the Turkish README pins; the case
packages come from PYTHONPATH and PuLP, which that venv lacks, from a folder holding only PuLP 3.3.2 (`pip
install --target`), so nothing is installed into the venv and the Turkish `cikti/` is not touched.)
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CASE = Path.cwd()                                 # the Turkish case directory
sys.path.insert(0, str(CASE))                     # analiz.py, rapor.py, senaryolar.py


def array_digest(df) -> dict:
    """`small_en.array_digest`, the same code: the rows, the columns and the SHA-256 of every column's values
    as float64 in column order (logs are numeric)."""
    h = hashlib.sha256()
    for c in df.columns:
        a = np.ascontiguousarray(df[c].to_numpy(dtype=np.float64))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "digest": h.hexdigest()}


def main(out: str) -> None:
    from allocation import motor  # noqa: PLC0415 — the Turkish cases, from PYTHONPATH
    from kiriklik import hikaye, oyun, simulasyon  # noqa: PLC0415

    import rapor  # noqa: PLC0415
    import senaryolar  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ortam = oyun.Ortam(olcek="kucuk", onbellek=out / "kosular", cikti=out / "cikti")
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {motor._tepe_bellek_gb()} GB", flush=True)

    oyun.izgara("hepsi", "kucuk", ortam=ortam)
    stage("grid")
    oyun.olc(olcek="kucuk", ortam=ortam)
    stage("measure")
    shutil.copyfile(CASE / "cikti" / "analiz.json", ortam.cikti / "analiz.json")
    hikaye.yaz(hikaye.kur(ortam), ortam.cikti / "hikaye.json")
    stage("story")
    kayit = json.loads(ortam.oyun_yolu.read_text(encoding="utf-8"))
    demo = ortam.cikti / f"{senaryolar.DIZI}.json"
    senaryolar.yaz(senaryolar.uret(kayit), demo)
    v = rapor.hazirla(kucuk=True, cikti=ortam.cikti, demo_yol=demo, onbellek=ortam.onbellek,
                      planlar=ortam.planlar)
    kod, metin = rapor.tamponla(lambda: rapor.govde(v))
    if kod:
        raise SystemExit("the Turkish SMALL report broke its conservation checks")
    (ortam.cikti / "rapor.txt").write_text(metin, encoding="utf-8")
    stage("report")

    runs = {}
    for ad, e in sorted({**{simulasyon.lumoda_adi(int(p)): x for p, x in kayit["lumoda"].items()},
                         **kayit["kosular"]}.items()):
        k = motor._oku_tembel(motor._dizin(ortam.onbellek, ad, e["anahtar"]), e["anahtar"])
        runs[ad] = {yuva: array_digest(df.reset_index(drop=True)) for yuva, df in sorted(k.kayitlar.items())}
    stage("digests")
    (out / "small.json").write_text(json.dumps({"kosular": runs, "sure_sn": clock,
                                                "tepe_bellek_gb": motor._tepe_bellek_gb()},
                                               ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "kosular", ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
