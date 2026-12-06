r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case `vakalar/markdown` runs its whole pipeline on the generator's SMALL world (the README's
"KÜÇÜK ölçek"): the calibration (18 runs), the grid (path 0: lumoda + 8 arms × 2 seasons; paths 1–4: lumoda +
6 arms × 2 seasons), the ablation block (4 runs), the analysis, the story, the demo file and the report
(`--kucuk`, always a draft). Written to OUT: the case's outputs (`cikti/`: game record, calibration,
analysis, story, demo file, report, the per-option measurement tables) and `small.json` (per run the digest
of every log; per path and test season what was learnt; the stage times and the peak memory). The run cache
and the learning cache go to OUT too and are deleted at the end (the digests are taken first).
`small_en.py` does the same with the English case; `tests/test_parity.py` (marker `parity`) compares the
two through the glossary.

    cd C:\Claude\perakendeanalitigi\vakalar\markdown
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\markdown-calendar\tests\parity\small_tr.py ^
        C:\Claude\retailanalyticslab\cases\markdown-calendar\output\parity\small_tr

(The Turkish venv `vakalar/replenishment/.venv` has exactly the library versions the Turkish README pins;
the markdown, allocation and kumeleme packages come from PYTHONPATH, so nothing is installed into it and the
Turkish `cikti/` is not touched.)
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
    from markdown import hikaye, oyun  # noqa: PLC0415

    import analiz  # noqa: PLC0415
    import rapor  # noqa: PLC0415
    import senaryolar  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ortam = oyun.Ortam(olcek="kucuk", onbellek=out / "kosular", cikti=out / "cikti", ogrenme=out / "ogrenme",
                       ilerleme=False)
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {motor._tepe_bellek_gb()} GB", flush=True)

    oyun.kalibrasyon(ortam)
    stage("calibration")
    oyun.kos_hepsi("hepsi", ortam)
    stage("grid")
    oyun.kos_hepsi("ablasyon", ortam)
    stage("ablation")
    analiz.yaz(analiz.kur(ortam), ortam.cikti / "analiz.json")
    stage("analysis")
    h = hikaye.kur(ortam)
    hikaye.hedef(ortam).write_text(json.dumps(hikaye._jsonla(h), ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8", newline="\n")
    stage("story")
    kayit = json.loads(ortam.oyun_yolu.read_text(encoding="utf-8"))
    demo = ortam.cikti / f"{senaryolar.DIZI}.json"
    senaryolar.yaz(senaryolar.uret(kayit), demo)
    v = rapor.hazirla(kucuk=True, cikti=ortam.cikti, demo_yol=demo, onbellek=ortam.onbellek)
    kod, metin = rapor.tamponla(lambda: rapor.govde(v))
    if kod:
        raise SystemExit("the Turkish SMALL report broke its conservation checks")
    (ortam.cikti / "rapor.txt").write_text(metin, encoding="utf-8")
    stage("report")

    runs = {}
    for ad, e in sorted(kayit["kosular"].items()):
        k = motor._oku_tembel(motor._dizin(ortam.onbellek, ad, e["anahtar"]), e["anahtar"])
        runs[ad] = {yuva: array_digest(df.reset_index(drop=True)) for yuva, df in sorted(k.kayitlar.items())}
    learnt = {}
    for p in (0, *oyun.YOLLAR):
        Y = oyun.Yol(p, ortam)
        for s in ("AW24", "SS25"):
            og = Y.ogrenilen(s)
            learnt[f"{p}|{s}"] = {
                "eps_kampanya": og.eps_kampanya, "eps_markdown": og.eps_markdown, "eps_saf": og.eps_saf,
                "kalinti": og.kalinti, "iade": og.iade, "islem": og.islem, "sezonlar": list(og.sezonlar),
                "hafta_gunu": [[k[0], k[1], v] for k, v in og.hafta_gunu.items()], "ozel_gun": og.ozel_gun,
                "yasam": [list(r) for r in og.yasam.itertuples(index=False, name=None)],
                "beden_payi": array_digest(og.beden_payi[["pay"]])}
        del Y
    stage("digests")
    (out / "small.json").write_text(json.dumps({"kosular": runs, "ogrenilen": learnt, "sure_sn": clock,
                                                "tepe_bellek_gb": motor._tepe_bellek_gb()},
                                               ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "kosular", ignore_errors=True)
    shutil.rmtree(out / "ogrenme", ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
