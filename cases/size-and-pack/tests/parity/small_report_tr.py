r"""The Turkish side of the SMALL-world report parity (after `small_tr.py` and `analysis_tr.py`).

The Turkish report (`rapor.py`) in its SMALL draft mode on the Turkish SMALL outputs this folder's
scripts wrote: the grid's `oyun.json` and run cache (`output/parity/tr_tmp/`), the analysis
(`output/parity/analysis_tr.json`, copied to `tr_tmp/output/analiz.json` where the report reads
it), a SMALL demo file built from those two by `senaryolar.uret` (`tr_tmp/beden-koli.json`), and the
Store clustering case's tracked `kumeler.json` (the report's default). No data is read and nothing
runs: seconds. `small_report_en.py` does the same with the English case; `tests/test_parity.py`
compares the two texts line by line (`lines.py`).

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\beden-paket;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\ortak
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_report_tr.py ^
        output\parity\small_report_tr.txt
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARITY = HERE.parents[1] / "output" / "parity"
TMP = PARITY / "tr_tmp"
TR_CASE = Path(r"C:\Claude\perakendeanalitigi\vakalar\beden-paket")


def main(out: str) -> None:
    sys.path.insert(0, str(TR_CASE))
    import rapor  # noqa: PLC0415 — the Turkish case's report
    import senaryolar  # noqa: PLC0415

    analysis = json.loads((PARITY / "analysis_tr.json").read_text(encoding="utf-8"))["analysis"]
    (TMP / "output" / "analiz.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    game = json.loads((TMP / "output" / "oyun.json").read_text(encoding="utf-8"))
    demo = senaryolar.yaz(senaryolar.uret(game, analysis), TMP / "beden-koli.json")
    v = rapor.hazirla(kucuk=True, taslak=True, cikti=TMP / "output", demo_yol=demo, onbellek=TMP / "runs")
    code, text = rapor.tamponla(lambda: rapor.govde(v))
    if code:
        raise SystemExit("the Turkish SMALL report broke its conservation checks")
    path = Path(out)
    path.write_text(text, encoding="utf-8")
    print(f"written: {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main(sys.argv[1])
