r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case `vakalar/rasyonalizasyon` runs its whole pipeline on the generator's SMALL world (the
README's "KÜÇÜK ölçek"): the grid (blocks `yol0`, `yollar`, `derinlik`: 65 runs, of which the arms that cut
nothing are their path's Lumoda run), the measurement (`olc`), the analysis, the story, the demo file and the
report (`--kucuk`, always a draft). Everything is written to OUT: the case's outputs (`cikti/`: the game
record, the decision records and their valuation tables, the transfer-share inputs, the analysis, the story,
the demo file, the report) and `small.json`: per run the digest of every decision log and of every numeric
column of every table and of the hidden truth (`array_digest`), its row counts and truth totals; the stage
times and the peak memory. The run cache and the published-form databases go to OUT too and are deleted at
the end (the digests are taken first). `small_en.py` does the same with the English case;
`tests/test_parity.py` (marker `parity`) compares the two through the glossary.

    cd C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon
    set PYTHONIOENCODING=utf-8
    set PYTHONDONTWRITEBYTECODE=1
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\markdown
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\sku-rationalisation\tests\parity\small_tr.py ^
        C:\Claude\retailanalyticslab\cases\sku-rationalisation\output\parity\small_tr

(The Turkish venv `vakalar/replenishment/.venv` has the library versions the Turkish README pins and the
generator installed editable from the Turkish checkout, which carries `ilk_alim_carpani`; the case and the
allocation, kumeleme and markdown packages come from PYTHONPATH, so nothing is installed into it and the
Turkish `cikti/` is not touched.)
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CASE = Path.cwd()                                 # the Turkish case directory
sys.path.insert(0, str(CASE))                     # analiz.py, rapor.py, senaryolar.py


def array_digest(df) -> dict:
    """`small_en.array_digest`, the same code: the rows, the numeric columns (int, float, bool; datetimes as
    int64 nanoseconds) in column order and the SHA-256 of their values as float64 (NaN normalised)."""
    h = hashlib.sha256()
    n = 0
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            continue
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            a = s.to_numpy(dtype="datetime64[ns]").astype(np.int64).astype(np.float64)
        else:
            a = np.ascontiguousarray(s.to_numpy(dtype=np.float64, na_value=np.nan))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
        n += 1
    return {"rows": int(len(df)), "numeric_columns": n, "digest": h.hexdigest()}


def write_json(path: Path, x) -> None:
    """JSON with numpy scalars as Python numbers (`small_en.write_json`, the same code)."""
    path.write_text(json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")


def story_parts(hikaye, k) -> dict:
    """The story's measurement without the scene (`hikaye_parcalari.json`; `small_en.story_parts`): per game season
    the rule's option table, the Collection base, the pool and the candidates; the demo measurement of the
    subcategory of the first option the rule cut (the first season with a cut). The SMALL world may not hold a
    scene (no season with candidates in both directions), and then `hikaye.json` is not written: these parts are
    the story code's numbers all the same."""
    from rasyonalizasyon import sabitler  # noqa: PLC0415

    o = hikaye._Olcum(k)
    parts, first = {}, None
    for z in sabitler.OYUN_SEZONLARI:
        t, b = o.ot(z), o.taban(z)
        m = b["medyan_oran"]
        parts[z] = {"tablo": t.to_dict("records"), "taban": b, "havuz": hikaye.havuz(t, m),
                    "adaylar": hikaye.adaylar(t, medyan=m).to_dict("records")}
        if first is None and len(t):
            first = str(t["alt_kategori"].iloc[0])
    parts["demo"] = {"alt_kategori": first,
                     "sezonlar": {z: hikaye.demo_olcumu(o, first, z) for z in sabitler.OYUN_SEZONLARI}}
    return parts


def main(out: str) -> None:
    from allocation import motor  # noqa: PLC0415 — the Turkish cases, from PYTHONPATH
    from rasyonalizasyon import hikaye, oyun  # noqa: PLC0415

    import analiz  # noqa: PLC0415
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

    oyun.kos_izgara(oyun.BLOKLAR, ortam)
    stage("grid")
    oyun.olc(ortam)
    stage("measure")
    a = analiz.olc(ortam)
    (ortam.cikti / "analiz.json").write_text(json.dumps(a, ensure_ascii=False, indent=1, sort_keys=True),
                                             encoding="utf-8")
    stage("analysis")
    k = hikaye.Kaynak(cikti=ortam.cikti, onbellek=ortam.onbellek)
    try:
        hikaye.yaz(k)
        story_error = None
    except ValueError as e:              # the SMALL world may have no scene (no season with both directions)
        story_error = str(e)
    write_json(ortam.cikti / "hikaye_parcalari.json", story_parts(hikaye, k))
    stage("story")
    if story_error is None:
        h = senaryolar.oku_hikaye(ortam.cikti / "hikaye.json")
        senaryolar.yaz(senaryolar.uret(h), ortam.cikti / f"{senaryolar.DIZI}.json")
    v = rapor.hazirla(kucuk=True, cikti=ortam.cikti, onbellek=ortam.onbellek)
    kod, metin = rapor.tamponla(lambda: rapor.govde(v))
    if kod:
        raise SystemExit("the Turkish SMALL report broke its conservation checks")
    (ortam.cikti / "rapor.txt").write_text(metin, encoding="utf-8")
    stage("report")

    kayit = json.loads(ortam.oyun_yolu.read_text(encoding="utf-8"))
    runs, seen = {}, set()
    for ad, e in sorted(kayit["kosular"].items()):
        dizin = None
        for d in ortam.onbellek.glob(f"*_{e['anahtar'][:20]}"):
            dizin = d
        if dizin is None or dizin.name in seen:
            continue
        seen.add(dizin.name)
        r = motor._oku_tembel(dizin, e["anahtar"])
        runs[dizin.name.rsplit("_", 1)[0]] = {
            "logs": {yuva: array_digest(df.reset_index(drop=True)) for yuva, df in sorted(r.kayitlar.items())},
            "tables": {t: array_digest(r.tablo(t)) for t in sorted(r.meta["tablolar"])},
            "truth": array_digest(r.tablo("gercek")),
            "row_counts": r.meta["satir_sayilari"], "truth_totals": r.meta["gercek_toplamlari"]}
    stage("digests")
    (out / "small.json").write_text(json.dumps({"runs": runs, "seconds": clock, "story_error": story_error,
                                                "peak_memory_gb": motor._tepe_bellek_gb()},
                                               ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "kosular", ignore_errors=True)
    shutil.rmtree(ortam.yayimlanan, ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
