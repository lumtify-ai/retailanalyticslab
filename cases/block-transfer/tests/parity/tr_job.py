"""Block-transfer parity job, Turkish side: reads the Turkish run's plan cache.

Run with the Turkish case's venv python (`vakalar/blok-transfer/.venv`); never imported
by the English package. It only reads: the Turkish v4 file, the Turkish code and the
Turkish plan cache (`vakalar/blok-transfer/cikti/planlar`). `en_job.py` is its mirror
image; `tests/test_parity.py` runs both and compares.

    python tr_job.py OUT [--mps] [--only LABEL ...]

For every cell of `cells.py` it computes the Turkish cache key with the Turkish code
(`degerlendirme.onbellek_anahtari`: decision date, parameters, method, value, the v4
file's path/size/mtime, the Turkish code's digest), so it finds the very plan the
Turkish report and demo JSON read, and writes:

    OUT/index.json             label → key, found, the cached metadata (durum, sure_sn,
                               sayaclar, amac, sinir) as cached, Turkish names
    OUT/plans/<label>.parquet  the cached moves, unchanged (Turkish names and ids)
    OUT/mps/<label>.mps        with --mps, for every MIP cell: the model the Turkish code
                               builds (`mip.kur`), written as CBC receives it
                               (`writeMPS(rename=1)`); no solve

A key that is not found means the Turkish code, the Turkish v4 file or its mtime
changed after the Turkish run; the English test then fails and says so.
"""

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402

from blok_transfer import degerlendirme  # noqa: E402
from blok_transfer.cekirdek import adaylar, terazi, veri  # noqa: E402
from blok_transfer.cekirdek.parametreler import Parametreler  # noqa: E402
from blok_transfer.cozuculer import mip  # noqa: E402

TR_CACHE = Path(degerlendirme.PAKET_KOKU).parent / "cikti" / "planlar"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--mps", action="store_true")
    a.add_argument("--only", action="append", default=None, help="only these labels (a smoke check)")
    args = a.parse_args()
    out: Path = args.out
    (out / "plans").mkdir(parents=True, exist_ok=True)
    (out / "mps").mkdir(parents=True, exist_ok=True)

    con = veri.baglan()
    karar = veri.karar_ani(con)
    veri.gorunumler(con, karar)
    index = {}
    for floor, cap, method, value in cells.cells():
        label = cells.label(floor, cap, method, value)
        if args.only and label not in args.only:
            continue
        p = replace(Parametreler(), verici_cover_esigi=float(floor), alici_cover_tavani=float(cap))
        key = degerlendirme.onbellek_anahtari(con, karar, p, method, cells.VALUE_TR[value])
        meta, moves = TR_CACHE / f"{key}.json", TR_CACHE / f"{key}.parquet"
        found = meta.exists() and moves.exists()
        entry = {"key": key, "found": found}
        if found:
            entry.update(json.loads(meta.read_text(encoding="utf-8")))
            shutil.copyfile(moves, out / "plans" / f"{cells.file_name(label)}.parquet")
        index[label] = entry
        if args.mps and method == "mip":
            veri.gorunumler(con, karar)
            df = terazi.agirliklandir(adaylar.uret(con, karar, p), p, deger=cells.VALUE_TR[value])
            kapasite = adaylar.kapasite_boslugu(con, karar, tepe_hafta=p.tepe_hafta)
            model, _, _ = mip.kur(df, kapasite, p)
            model.writeMPS(str(out / "mps" / f"{cells.file_name(label)}.mps"), rename=1)
    index["_decision_date"] = karar.isoformat()
    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "done.json").write_text("{}", encoding="utf-8")


if __name__ == "__main__":
    main()
