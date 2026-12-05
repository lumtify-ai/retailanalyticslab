r"""The Turkish side of the SMALL-world parity (run with a Turkish venv, never with this repo's).

The Turkish case `vakalar/yasam-egrisi` runs its whole pipeline on the generator's SMALL world (the README's
"KÜÇÜK ölçek"): the control arm's calibration (18 runs), the accuracy grid (5 paths × 2 seasons × 11 curve
arms; no simulation), the money grid (5 paths × (Lumoda + 2 seasons × (4 `opt` curve arms + `kural`)) = 55
runs), the analysis, the story's scene, the report (`--kucuk`, always a draft) and the demo file read from it.
Written to OUT: the case's outputs (`cikti/`: game record, calibration, analysis, scene, report, curve cache,
referee cache) and `small.json`:

    curves      per (curve arm, season, path) every column of the curve table, in full (small tables)
    trends      per test season the referee's trend table: per column the SHA-256 of its values (numeric
                columns as float64; text columns as their factor codes plus the list of distinct values)
    runs        per money run the digest of every log (`array_digest`)
    checks      the report's conservation checks in order: (kind, passed)
    demo        the demo file `senaryolar.uret` builds from the draft report (or the error it raised)
    seconds, peak_memory_gb

The run cache and the learning cache go to OUT too and are deleted at the end (the digests are taken first).
`small_en.py` does the same with the English case; `tests/test_parity.py` (marker `parity`) compares the two
through the glossary.

    cd C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python ^
        C:\Claude\retailanalyticslab\cases\life-cycle-curve\tests\parity\small_tr.py ^
        C:\Claude\retailanalyticslab\cases\life-cycle-curve\output\parity\small_tr

(The Turkish venv `vakalar/replenishment/.venv` has exactly the library versions the Turkish README pins; the
case packages come from PYTHONPATH, so nothing is installed into it and the Turkish `cikti/` is not touched.)
"""

import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CASE = Path.cwd()                                 # the Turkish case directory
sys.path.insert(0, str(CASE))                     # analiz.py, rapor.py, senaryolar.py

_CURVE_FILE = re.compile(r"^(?P<arm>.+)_(?P<season>AW24|SS25)_y(?P<path>\d)_[0-9a-f]{16}\.parquet$")


def array_digest(df) -> dict:
    """`small_en.array_digest`, the same code: the rows, the columns and the SHA-256 of every column's values
    as float64 in column order (logs are numeric)."""
    h = hashlib.sha256()
    for c in df.columns:
        a = np.ascontiguousarray(df[c].to_numpy(dtype=np.float64))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "digest": h.hexdigest()}


def column_digests(df: pd.DataFrame) -> dict:
    """`small_en.column_digests`, the same code: per column its kind and digest. Numeric: the SHA-256 of the
    float64 values. Text: the distinct values in order of first appearance and the SHA-256 of the codes."""
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            a = np.ascontiguousarray(s.to_numpy(dtype=np.float64))
            out[str(c)] = {"kind": "number",
                           "digest": hashlib.sha256(np.where(np.isnan(a), np.nan, a).tobytes()).hexdigest()}
        else:
            codes, uniques = pd.factorize(s.astype(str), sort=False)
            out[str(c)] = {"kind": "text", "values": [str(u) for u in uniques],
                           "digest": hashlib.sha256(np.ascontiguousarray(codes.astype(np.int64)).tobytes())
                           .hexdigest()}
    return {"rows": int(len(df)), "columns": out}


def _plain(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return str(v)
    return v


def curve_tables(folder: Path) -> dict:
    """Every cached curve table in full: {"arm|season|path": {"columns", "rows"}}."""
    out = {}
    for f in sorted(Path(folder).glob("*.parquet")):
        m = _CURVE_FILE.match(f.name)
        if not m:
            continue
        t = pd.read_parquet(f)
        out[f"{m['arm']}|{m['season']}|{m['path']}"] = {
            "columns": [str(c) for c in t.columns],
            "rows": [[_plain(x) for x in r] for r in t.itertuples(index=False, name=None)]}
    return out


def main(out: str) -> None:
    from allocation import motor  # noqa: PLC0415 — the Turkish cases, from PYTHONPATH
    from markdown import oyun as md_oyun  # noqa: PLC0415
    from yasam_egrisi import hakem, hikaye, oyun, sabitler  # noqa: PLC0415

    import analiz  # noqa: PLC0415
    import rapor  # noqa: PLC0415
    import senaryolar  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ortam = md_oyun.Ortam(olcek="kucuk", onbellek=out / "kosular", cikti=out / "cikti", ogrenme=out / "ogrenme",
                          ilerleme=False)
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {motor._tepe_bellek_gb()} GB", flush=True)

    oyun.kalibrasyonu_kur(ortam)
    stage("calibration")
    oyun.dogruluk_izgarasi(ortam=ortam)
    stage("accuracy")
    oyun.para_izgarasi(ortam=ortam)
    stage("money")
    analiz.yaz(0, ortam=ortam)
    stage("analysis")
    hikaye.yaz(ortam=ortam)
    stage("story")

    # The SMALL world legitimately breaks some checks that hold in the full world (a finding such as "the
    # heaviest subcategory is the most biased", a direction read from differences that print as 0.00). The
    # report's own count (LIMITS) would stop the print, so `korunum` is replaced on both sides by the same
    # lenient wrapper: it counts with every check passed; the checks and their outcomes are kept below.
    real_check = rapor.korunum
    rapor.korunum = lambda ek, taban=True: real_check([(t, m, True, c) for t, m, _ok, c in ek], taban=False)
    v = rapor.hazirla(ortam, taslak=True)
    code, text = rapor.tamponla(lambda: rapor.govde(v))
    if code:
        raise SystemExit("the Turkish SMALL report did not print")
    (ortam.cikti / "rapor-taslak.txt").write_text(text, encoding="utf-8")
    checks: list = []
    for _name, section in rapor.BOLUMLER:        # the same sections again, collecting the checks
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                section(v, checks)
            except rapor.Eksik as e:
                checks.append((f"<missing {_name}>", "; ".join(e.neler), False, ""))
    try:
        demo = senaryolar.uret(text)
    except Exception as e:  # noqa: BLE001 — recorded, compared with the English error's presence
        demo = {"error": f"{type(e).__name__}: {e}"}
    stage("report")

    record = json.loads(ortam.oyun_yolu.read_text(encoding="utf-8"))
    runs = {}
    for name, e in sorted((record.get("kosular") or {}).items()):
        k = motor._oku_tembel(motor._dizin(ortam.onbellek, name, e["anahtar"]), e["anahtar"])
        runs[name] = {hook: array_digest(df.reset_index(drop=True)) for hook, df in sorted(k.kayitlar.items())}
    trends = {s: column_digests(hakem.egilim(0, s, ortam).tablo) for s in sabitler.TEST_SEZONLARI}
    curves = curve_tables(ortam.cikti / "egriler")
    stage("digests")
    (out / "small.json").write_text(json.dumps(
        {"curves": curves, "trends": trends, "runs": runs,
         "checks": [[kind, bool(ok)] for kind, _text, ok, _class in checks],
         "demo": demo, "seconds": clock, "peak_memory_gb": motor._tepe_bellek_gb()},
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "kosular", ignore_errors=True)
    shutil.rmtree(out / "ogrenme", ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
