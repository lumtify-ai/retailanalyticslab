r"""The Turkish side of the SMALL-world `analysis.json` parity (after `small_tr.py`, whose run cache
in `output/parity/tr_tmp/` it reads; the analysis starts no simulation).

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\beden-paket;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\analysis_tr.py ^
        output\parity\analysis_tr.json
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = HERE.parents[1] / "output" / "parity" / "tr_tmp"


def main(out: str) -> None:
    import analiz  # noqa: PLC0415 — the Turkish case root, from PYTHONPATH
    from beden_paket import oyun  # noqa: PLC0415

    ortam = oyun.Ortam(olcek="kucuk", onbellek=TMP / "runs", cikti=TMP / "output", ilerleme=False)
    result = analiz._jsonla(analiz.kur(ortam))
    path = Path(out)
    path.write_text(json.dumps({"analysis": result}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1])
